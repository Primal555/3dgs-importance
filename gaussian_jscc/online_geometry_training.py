"""Online coordinate pretraining, receiver adaptation and full-scene render finetuning."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from .center_full_render import digest
from .center_screen_experiment import load, read
from .online_geometry import STAGES
from .online_geometry_bundle import restore
from .online_geometry_scene import decoded_scene, packet, render_gradient, sources
from .perceptual_objective import PerceptualImageObjective, PerceptualMultiViewRenderTask
from .range_experiment import write
from .rendering import render


@dataclass(frozen=True)
class Visit:
    scene: str
    start: int
    blocks: int
    layout: int
    draw: int
    snr: float
    views: tuple


def visit(scene, stage, index, args, validation=None):
    """The same index reproduces every draw on resume. Validation has a separate seed space."""
    full = stage == 'render'
    training = validation is None
    # The three complementary waves also use draw+100000000. Reserve 64 seeds
    # per visit and keep all training seeds below the next band.
    slot = index if training else validation[0] + (32 if full else 0)
    layout = (5000000 if training else 8000000)+slot
    offset = (args.seed*104729 + slot) % 1500000
    draw = (500000000 if training else 800000000)+64*offset
    rng = random.Random(args.seed+layout)
    db = rng.uniform(args.snr_min, args.snr_max) if training else validation[1]
    if full:
        names = scene.record['train_view_names' if training else 'validation_view_names']
        n = args.views_per_step if training else args.validation_views
        chosen = tuple(rng.sample(names, n))
        start, blocks = 0, scene.blocks
    else:
        # Match split_noise_data.positions: 16 strata, with disjoint 40-block
        # strips for validation and test. Render training later uses full scenes
        # and is evaluated on disjoint cameras instead of cropped windows.
        width = scene.blocks//16
        blocks = args.blocks
        if width < 80+blocks:
            raise ValueError('too many blocks per spatial window')
        if training:
            start = rng.randrange(16)*width+rng.randint(80, width-blocks)
        else:
            start = (slot % 16)*width+rng.randint(0, 40-blocks)
        chosen = ()
    return Visit(scene.name, start, blocks, layout+args.seed, draw, db, chosen)


def deliver(model, attribute, scene, spec, batch):
    p = packet(scene, attribute, spec.start, spec.blocks, spec.layout, spec.snr, spec.draw,
               batch, attributes=bool(spec.views))
    rx = model(p.points, p.counts, scene.geom, p.gains, spec.snr, spec.draw)
    ref = torch.as_tensor(p.points, device=rx.unit.device, dtype=rx.unit.dtype)
    span = scene.geom.span.to(ref)
    target = ref*span+scene.geom.lower.to(ref)
    distance = (rx.xyz(rx.unit)-target).square().sum(1)
    local = (rx.xyz(rx.local)-target).square().sum(1)
    mse = distance.mean()
    # One XYZ16 cell diagonal gives a fixed, scene-specific length scale.
    xyz = torch.log1p(mse/(span/65535.).square().sum().clamp_min(1.e-20))
    fields = dict(rx.fields, attributes=p.attribute_uses)
    stats = dict(**asdict(spec), points=len(ref), fields=fields, uses=sum(fields.values()),
                 retained_tiers=torch.bincount(p.tiers, minlength=4)[1:].tolist(),
                 power=rx.power, pilot_power=rx.pilot_power, estimated_snr=-10*math.log10(rx.power),
                 world_rmse=float(mse.detach().sqrt()), local_rmse=float(local.detach().mean().sqrt()),
                 xyz_loss=float(xyz.detach()), log_range_mse=float(rx.log_range_mse.detach()),
                 mean_gate=float(rx.acceptance.detach()))
    if not all(math.isfinite(v) for v in stats.values() if isinstance(v, float)):
        raise FloatingPointError('nonfinite JSCC measurement')
    return p, rx, xyz, stats


def backward_render(attribute, scene, spec, args, views, p, rx, xyz, stats):
    camera_map, ref = views
    objective = PerceptualImageObjective('mse_ssim', 1/3, rx.unit.device)
    task = PerceptualMultiViewRenderTask([camera_map[n] for n in spec.views], ref, scene.degree,
                                         scene.record['white_background'], objective)
    image_loss, gradient = render_gradient(attribute, p, rx, args.attribute_batch, task)
    # VJP through the exact same observation. No second send, optimizer step or fresh noise.
    loss = image_loss+args.xyz_weight*xyz
    torch.autograd.backward((loss, rx.unit), (None, gradient))
    stats.update(image_loss=float(image_loss), image_mse=task.stats['image_mse'],
                 ssim_loss=task.stats['image_ssim_loss'], xyz_image_grad=float(gradient.norm()))
    return loss


def train_pass(model, attribute, scene, stage, spec, args, views=None):
    p, rx, xyz, stats = deliver(model, attribute, scene, spec, args.attribute_batch)
    if stage == 'render':
        loss = backward_render(attribute, scene, spec, args, views, p, rx, xyz, stats)
    else:
        loss = xyz
        if stage == 'codec':
            loss = loss+args.range_weight*rx.log_range_mse
        loss.backward()
    stats['loss'] = float(loss.detach())
    if not math.isfinite(stats['loss']):
        raise FloatingPointError('nonfinite objective')
    return stats


def psnr(a, b):
    mse = (a-b).square().mean()
    return float(-10*mse.clamp_min(1.e-12).log10())


@torch.no_grad()
def evaluate(model, attribute, scene, spec, args, views=None):
    p, rx, _, stats = deliver(model, attribute, scene, spec, args.attribute_batch)
    if views is not None:
        decoded = decoded_scene(attribute, p, rx, args.attribute_batch)
        camera_map, reference = views
        metrics = []
        for name in spec.views:
            camera = camera_map[name]
            image = render(decoded, camera, scene.degree, scene.record['white_background'])
            target = reference.get(camera, image.device)
            with Image.open(camera.photo_path) as img:
                rgb = img.convert('RGB').resize((camera.image_width, camera.image_height))
                photo = torch.as_tensor(np.asarray(rgb, dtype=np.float32)/255., device=image.device)
            photo = photo.permute(2, 0, 1)
            metrics.append(dict(name=name, source_psnr=psnr(image, target),
                                photo_psnr=psnr(image, photo), source_photo_psnr=psnr(target, photo)))
        stats['view_metrics'] = metrics
        for key in ('source_psnr', 'photo_psnr', 'source_photo_psnr'):
            stats[key] = sum(v[key] for v in metrics)/len(metrics)
    return stats


def append(path, row):
    with path.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(row, allow_nan=False)+'\n')


def save(path, model, optimizer, stage, step, plan):
    tmp = path.with_suffix('.tmp')
    # A stopped process can leave partially written metrics after its last complete update.
    offsets = {p.name: p.stat().st_size for p in (path.parent/'training.jsonl', path.parent/'validation.jsonl')
               if p.exists()}
    torch.save(dict(geometry=model.state_dict(), optimizer=optimizer.state_dict(), stage=stage,
                    step=step, plan=plan, offsets=offsets), tmp)
    tmp.replace(path)


def validation(model, attr, scenes, stage, step, args, cameras):
    model.eval()
    print('validation', stage, step, flush=True)
    for i, scene in enumerate(scenes):
        windows = 1 if stage == 'render' else args.validation_windows
        for j in range(windows):
            # Use paired standardized AWGN, layout, and camera draws across SNRs.
            for db in args.validation_snr:
                spec = visit(scene, stage, 0, args, (i*16+j*16//windows, db))
                stats = evaluate(model, attr, scene, spec, args, cameras.get(scene.name))
                append(args.out/'validation.jsonl', dict(stage=stage, step=step, **stats))
                print(scene.name, db, 'XYZ', stats['world_rmse'],
                      'source/photo', stats.get('source_psnr'), stats.get('photo_psnr'), flush=True)
    model.train()


def preflight(model, attr, scenes, args):
    """Check every gradient path without changing weights or initializing an optimizer."""
    from .render_objective import MultiViewRenderTask
    for scene in scenes:
        views = scene.views()
        for stage in STAGES[:2]:
            model.stage(stage)
            model.zero_grad(set_to_none=True)
            spec = visit(scene, stage, 0, args)
            stats = train_pass(model, attr, scene, stage, spec, args)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if norm <= 0:
                raise RuntimeError(f'{stage} has no gradient')
            print(scene.name, stage, 'XYZ', stats['world_rmse'], 'grad', float(norm), flush=True)
        model.stage('render')
        model.zero_grad(set_to_none=True)
        if next(model.parameters()).is_cuda:
            spec = visit(scene, 'render', 0, args)
            stats = train_pass(model, attr, scene, 'render', spec, args, views)
            if not stats['xyz_image_grad'] > 0:
                raise RuntimeError('renderer supplied no positional gradient')
            print(scene.name, 'full source render', stats['image_loss'], stats['uses'], flush=True)
        else:
            # CPU installations without the native CUDA renderer can still check
            # the complete attribute VJP and coordinate sender/receiver chain.
            class Probe(MultiViewRenderTask):
                def _terms(self, raw):
                    yield raw.square().mean()
            check = Visit(spec.scene, spec.start, min(spec.blocks, 4), spec.layout, spec.draw,
                          spec.snr, ('attribute-vjp',))
            p, rx, _, _ = deliver(model, attr, scene, check, args.attribute_batch)
            _, grad = render_gradient(attr, p, rx, args.attribute_batch, Probe([0], None, scene.degree))
            rx.unit.backward(grad)
            print(scene.name, 'CPU attribute gradient only, CUDA render pending', flush=True)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not norm > 0 or any(p.grad is not None for p in attr.parameters()):
            raise RuntimeError('invalid renderer gradient or unfrozen attributes')
        model.zero_grad(set_to_none=True)


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Use --device cpu --check for the non-rendering preflight.')
        torch.cuda.set_device(device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    model, attr, records = restore(args.initial, device)
    scenes = list(sources(args.manifest, args.root, records))
    if args.check:
        preflight(model, attr, scenes, args)
        return
    phases = [(k, getattr(args, k+'_steps'), getattr(args, k+'_lr')) for k in STAGES]
    if args.render_steps and device.type != 'cuda':
        raise ValueError('full scene rendering requires CUDA')
    cameras = {}
    if args.render_steps:
        import diff_gaussian_rasterization  # Check the native extension before training.
        cameras = {s.name: s.views() for s in scenes}
        for scene in scenes:
            visit(scene, 'render', 0, args)
            visit(scene, 'render', 0, args, (0, 10.))
    plan = {k: v for k, v in vars(args).items() if k not in
            ('initial', 'out', 'root', 'manifest', 'resume', 'check', 'device', 'threads')}
    plan.update(initial_sha256=digest(args.initial), attribute_id=attr.identity(),
                scope='Known mixed tier order and block lengths. One complex channel use per I/Q pair.',
                attribute_condition=10., source_ssim_weight=1/3, scenes=list(records),
                costs='Window stages send geometry and gains. Full-scene stage includes attributes.')
    resume = None
    if args.resume:
        resume = load(args.out/'latest.pt')
        if plan != resume['plan'] or read(args.out/'plan.json') != plan:
            raise ValueError('resume configuration differs')
        model.load_state_dict(resume['geometry'])
        logs = [(args.out/name, resume['offsets'][name]) for name in ('training.jsonl', 'validation.jsonl')]
        if any(offset < 0 or path.stat().st_size < offset for path, offset in logs):
            raise ValueError('incomplete metrics for this checkpoint')
        for path, offset in logs:
            with path.open('r+b') as stream:
                stream.truncate(offset)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out/'plan.json', plan)
    step = 0
    for stage, n, lr in phases:
        if n == 0 or (resume is not None and step+n <= resume['step']):
            step += n
            continue
        params = model.stage(stage)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.)
        if resume is not None and resume['stage'] == stage:
            optimizer.load_state_dict(resume['optimizer'])
        begin = step if resume is None else max(step, resume['step'])
        stage_views = cameras if stage == 'render' else {}
        if begin == step:
            validation(model, attr, scenes, stage, step, args, stage_views)
        for index in range(begin, step+n):
            start = time.monotonic()
            scene = scenes[index % len(scenes)]
            spec = visit(scene, stage, index, args)
            optimizer.zero_grad(set_to_none=True)
            stats = train_pass(model, attr, scene, stage, spec, args, stage_views.get(scene.name))
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            done = index+1
            stats.update(stage=stage, step=done, grad_norm=float(norm), seconds=time.monotonic()-start)
            if device.type == 'cuda':
                stats['peak_cuda_mb'] = torch.cuda.max_memory_allocated(device)/2**20
            append(args.out/'training.jsonl', stats)
            if done == begin+1 or done % 10 == 0:
                print(stage, done-step, '/', n, scene.name, 'SNR', round(spec.snr, 2),
                      'XYZ', stats['world_rmse'], 'grad', stats['grad_norm'], flush=True)
            if done % args.validate_every == 0 or done == step+n:
                validation(model, attr, scenes, stage, done, args, stage_views)
            if done == step+n:
                save(args.out/(stage+'.pt'), model, optimizer, stage, done, plan)
            if done == 1 or done % args.save_every == 0 or done == step+n:
                save(args.out/'latest.pt', model, optimizer, stage, done, plan)
        step += n
    print('completed', step, flush=True)



def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--initial', type=Path, default=Path('output/online_geometry_start_20261213/online_initial.pt'))
    parser.add_argument('--manifest', type=Path, default=Path('configs/attribute_context_three_scenes.json'))
    parser.add_argument('--root', type=Path, help='override the scene manifest root')
    parser.add_argument('--out', type=Path, help='new experiment path, or the existing path with --resume')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='forward and backward only, no weight update')
    mode.add_argument('--resume', action='store_true', help='resume from latest.pt with the same configuration')
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--blocks', type=int, default=32, help='Morton blocks per window in the first two stages')
    parser.add_argument('--attribute-batch', type=int, default=16, help='blocks per frozen attribute forward pass')
    parser.add_argument('--views-per-step', type=int, default=32, help='training cameras per full scene')
    parser.add_argument('--snr-min', type=float, default=5.)
    parser.add_argument('--snr-max', type=float, default=15.)
    parser.add_argument('--validation-snr', type=float, nargs='+', default=[5., 7.25, 10., 15.])
    parser.add_argument('--validation-views', type=int, default=8, help='fixed validation cameras per scene')
    parser.add_argument('--validation-windows', type=int, default=4, help='fixed windows per scene before rendering')
    parser.add_argument('--save-every', type=int, default=250)
    parser.add_argument('--validate-every', type=int, default=250)
    for stage, steps, lr in zip(STAGES, (8000, 8000, 1000), (1.e-5, 1.e-4, 1.e-6)):
        parser.add_argument('--'+stage+'-steps', type=int, default=steps, help='total updates over both scenes')
        parser.add_argument('--'+stage+'-lr', type=float, default=lr, help='learning rate for '+stage)
    parser.add_argument('--range-weight', type=float, default=1., help='log-range MSE weight during codec training')
    parser.add_argument('--xyz-weight', type=float, default=.001, help='XYZ regularization during rendering')
    args = parser.parse_args(argv)
    if not args.check and args.out is None:
        parser.error('--out is required for training')
    steps = [getattr(args, k+'_steps') for k in STAGES]
    if min(steps) < 0 or not 0 < sum(steps) <= 1500000:
        parser.error('invalid number of steps')
    if not 0 <= args.seed < 2**31:
        parser.error('seed must be in [0, 2**31)')
    if not 5. <= args.snr_min <= args.snr_max <= 15. or not all(5. <= s <= 15. for s in args.validation_snr):
        parser.error('the installed range sender supports SNR from 5 to 15 dB')
    if not 1 <= args.validation_windows <= 16 or not 2 <= args.blocks <= 40:
        parser.error('expected 1..16 validation windows and 2..40 blocks per window')
    if min(args.attribute_batch, args.threads, args.views_per_step, args.validation_views,
           args.save_every, args.validate_every) <= 0:
        parser.error('batch sizes, view counts and intervals must be positive')
    for value in [args.range_weight, args.xyz_weight]+[getattr(args, k+'_lr') for k in STAGES]:
        if not math.isfinite(value) or value <= 0:
            parser.error('loss weights and learning rates must be finite and positive')
    return args


if __name__ == '__main__':
    run(parse_args())
