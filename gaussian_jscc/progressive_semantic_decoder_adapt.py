"""Adapt only the semantic decoder to frozen progressive-channel outputs."""
import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
from statistics import fmean
import time

import torch

from .cli import device_for, seed_all
from .data import to_raw
from .modular_experiment import json_write
from .multiscene import manifest
from .perceptual_objective import PerceptualImageObjective, PerceptualMultiViewRenderTask
from .position_delivery import delivered_positions
from .progressive_attribute_channel import state_digest
from .progressive_attribute_evaluation import assess, layout_for
from .progressive_attribute_experiment import save
from .progressive_attribute_joint import cache_frozen_inputs, read_endpoint, validation_batches
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .refinement_views import RefinementViewCycle
from .render_objective import MultiViewRenderTask
from .render_validation import append_json
from .rendering import RenderReference
from .semantic_attribute_codec import attribute_objective, render_geometry_batches
from .semantic_attribute_metrics import directions_for
from .training import full_scene_step


FAMILY = 'progressive_semantic_decoder_adapt_v1'
TIERS = (1, 2, 3)
AWGN = 'awgn'
FINITE = 'finite_noiseless'
CLEAN = 'semantic_clean'
ANCHORS = [(FINITE, tier) for tier in TIERS] + [(CLEAN, 0)]
METRICS = ('source_psnr', 'photo_psnr')


def rotation(scene_names):
    """Five AWGN visits per tier plus one visit on every preservation path."""
    for visit in range(5):
        windows = [(AWGN, tier) for tier in TIERS] + ANCHORS[visit:visit+1]
        for path, tier in windows:
            for name in scene_names:
                yield name, path, tier


def digest_frozen(model):
    return state_digest({name: value for name, value in model.state_dict().items()
                         if not name.startswith('semantic.semantic_decoder.')})


@torch.no_grad()
def training_cache(model, scene, cached, snr, seed):
    """Cache only frozen inputs and teachers; AWGN is sampled anew at each visit."""
    device = next(model.parameters()).device
    model.eval()
    model.set_scene_geometry(scene.geometry)
    layouts = {tier: layout_for(scene, tier, seed, layers=3) for tier in TIERS}
    wires, positions = [], []
    latents, targets, raw = ({key: [] for key in ANCHORS} for _ in range(3))
    for i, data in enumerate(cached):
        data, q3 = data.to(device), layouts[3][i].to(device)
        active = q3 > 0
        xyz = delivered_positions(data[..., :3], q3, model.cfg)
        y = data[..., 59:]
        signal, scales = model.encode(y, q3, snr, xyz=xyz)
        wires.append((signal.cpu(), scales.cpu()))
        positions.append(xyz.cpu())
        for key in ANCHORS:
            path, tier = key
            z = y
            if path == FINITE:
                q = layouts[tier][i].to(device)
                end = model.prefix_widths[tier]
                if i == 0:
                    check_signal, check_scales = model.encode(y, q, snr, xyz=xyz)
                    torch.testing.assert_close(signal[..., :end], check_signal, atol=0, rtol=0)
                    torch.testing.assert_close(scales[:, :tier], check_scales, atol=0, rtol=0)
                z, _ = model.receive(signal[..., :end], scales[:, :tier], q, xyz, snr)
            pred = model.semantic.decode(z, active, xyz)[active]
            latents[key].append(z.cpu())
            targets[key].append(pred.cpu())
            raw[key].append(to_raw(pred, scene.geometry, model).cpu())
    references = {key: RenderReference(torch.cat(raw[key]), scene.degree, scene.white_background)
                  for key in ANCHORS}
    for reference in references.values():
        reference.max_cache_bytes = 128 * 1024**2
    return layouts, wires, positions, latents, targets, references


@torch.no_grad()
def recover_awgn(model, tier, layouts, wires, positions, snr, seed):
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    end = model.prefix_widths[tier]
    recovered = []
    for q, (signal, scales), xyz in zip(layouts[tier], wires, positions, strict=True):
        received = model.transmit(signal[..., :end].to(device), snr, generator=generator)
        z, _ = model.receive(received, scales[:, :tier].to(device), q.to(device), xyz.to(device), snr)
        recovered.append(z)
    return recovered


def update(model, scene, cache, path, tier, cameras, settings, scales, objective, step, attr_weight):
    layouts, wires, positions, latents, targets, references = cache
    key = path, tier
    model.set_scene_geometry(scene.geometry)
    model.semantic.semantic_decoder.train()
    if path == AWGN:
        z = recover_awgn(model, tier, layouts, wires, positions, settings.snr, settings.seed+1000003*step)
        target = [None] * len(z)
        task = PerceptualMultiViewRenderTask(cameras, scene.reference, scene.degree,
                                             scene.white_background, objective)
    else:
        z, target = latents[key], targets[key]
        task = MultiViewRenderTask(cameras, references[key], scene.degree, scene.white_background)

    def forward(features, q, context):
        latent, xyz, teacher = context
        active = q > 0
        pred = model.semantic.decode(latent.to(features.device), active, xyz.to(features.device))[active]
        directions = directions_for(scene, features, active, cameras)
        expected = features[active] if teacher is None else teacher.to(features.device)
        attrs, terms = attribute_objective(pred, expected, scene.geometry, model, directions, scales)
        return to_raw(pred, scene.geometry, model), attrs, dict(terms, attributes=attrs)

    batches = list(zip(scene.groups, layouts[tier or 1], strict=True))
    contexts = list(zip(z, positions, target, strict=True))
    return full_scene_step(model, batches, scene.geometry, settings.snr, path, task,
                           attr_weight=attr_weight, profile=True,
                           **render_geometry_batches(model.semantic, scene, forward, contexts))


def change(a, b):
    return dict(before=a, after=b, change=b-a)


def paired(before, after, scope, scene, settings, source_id, *, layouts=TIERS):
    before_clean, before_rows = before['clean'], before['rows']
    after_clean, after_rows = after['clean'], after['rows']
    result = dict(clean={key: change(before_clean[key], after_clean[key]) for key in METRICS}, tiers={})
    for tier in layouts:
        cells = {}
        for path, count in ((FINITE, 1), (AWGN, settings.trials)):
            groups = [{r['trial']: r for r in rows if r['layer'] == tier and r['path'] == path}
                      for rows in (before_rows, after_rows)]
            if any(set(group) != set(range(count)) for group in groups):
                raise ValueError(f'{scene.name} q{tier} {path}: incomplete comparison')
            pairs = [(groups[0][i], groups[1][i]) for i in range(count)]
            names = scene.record[f'{scope}_view_names']
            for i, (a, b) in enumerate(pairs):
                if a['codec_id'] != source_id or any(
                        (r['scene'], r['scope'], r['snr_db'], r['seed']) !=
                        (scene.name, scope, settings.snr, settings.seed+1000+i)
                        or [v['view'] for v in r['views']] != names for r in (a, b)):
                    raise ValueError(f'{scene.name} q{tier}: baseline pairing mismatch')
            cells[path] = {key: change(*(fmean(p[i][key] for p in pairs) for i in (0, 1)))
                           for key in METRICS}
            cells[path]['trial_photo_psnr_changes'] = [b['photo_psnr']-a['photo_psnr'] for a, b in pairs]
            cells[path]['channel_uses_per_pair'] = [[r['accounting']['total_channel_uses'] for r in p]
                                                   for p in pairs]
            if path == AWGN and scope == 'test':
                delivery = [(a['actual_delivery'], b['actual_delivery']) for a, b in pairs]
                success = [p for p in delivery if all(r['status'] == 'success' for r in p)]
                cells[path]['actual_delivery'] = dict(
                    attempts=count,
                    successes=[sum(p[i]['status'] == 'success' for p in delivery) for i in (0, 1)],
                    paired_successes=len(success),
                    metrics={key: change(*(fmean(p[i]['metrics'][key] for p in success) for i in (0, 1)))
                             for key in METRICS} if success else None)
        cells['noise_gap'] = {key: change(*(cells[FINITE][key][tag]-cells[AWGN][key][tag]
                                           for tag in ('before', 'after'))) for key in METRICS}
        result['tiers'][str(tier)] = cells
    return result


def evaluate(model, scene, cached, settings, folder, scope, baseline, source_id):
    assess(model, scene, cached, settings, folder, scope=scope, layers=TIERS, actual=scope == 'test')
    result = paired(baseline, read(folder/'summary.json'), scope, scene, settings, source_id)
    json_write(folder/'paired.json', result)
    for tier, row in result['tiers'].items():
        print(f'{scope} {scene.name} q{tier}: photos AWGN {row[AWGN]["photo_psnr"]["change"]:+.3f} dB, '
              f'finite {row[FINITE]["photo_psnr"]["change"]:+.3f} dB, '
              f'clean {result["clean"]["photo_psnr"]["change"]:+.3f} dB', flush=True)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def run(args):
    source, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('use separate source and output directories')
    model, parent, settings, source_id = load_endpoint(source)
    start = read(source/'complete.json')
    if start['step'] != 4400 or not parent.get('clean_photo_supervision'):
        raise ValueError('expected completed 4400-step clean-photo alternating endpoint')
    lookup = {s['name']: s for s in manifest(args.manifest)}
    specs = []
    for spec in parent['selected_scenes']:
        alternative = lookup.get(spec['name'])
        if alternative is None or alternative['role'] != spec['role']:
            raise ValueError(f'manifest must preserve the role for {spec["name"]}')
        for key in ('source', 'ply'):
            if not Path(alternative[key]).exists():
                raise FileNotFoundError(alternative[key])
        specs.append(dict(spec, source=alternative['source'], ply=alternative['ply']))
    settings.digital_python = str(args.digital_python.resolve())
    if not Path(settings.digital_python).is_file():
        raise FileNotFoundError(settings.digital_python)
    settings.lpips = False
    settings.record_symbol_diagnostics = False
    settings.grouped_attribute_supervision = False
    names = [s['name'] for s in specs if s['role'] == 'train']
    cycle = list(rotation(names))
    total = args.rounds*len(cycle)
    weights = parent['render_weights']
    supervision = parent['attribute_supervision']
    scales, attr_weight = supervision['scales'], supervision['attribute_weight']
    spec = dict(version=FAMILY, source_run=str(source), source_step=start['step'], source_codec_id=source_id,
                semantic_slot=parent['semantic_slot'], channel=parent['channel'],
                selected_scenes=specs, scene_records=parent['scene_records'], total_updates=total,
                evaluation=vars(settings), rounds=args.rounds, rotation=[list(x) for x in cycle],
                trainable='semantic.semantic_decoder only', frozen_sha256=digest_frozen(model), lr=args.lr,
                validate_every_rounds=args.validate_every_rounds, cost_protocol=parent['cost_protocol'],
                awgn_objective=dict(reference='source PLY', rgb_mse=1., ssim=weights['ssim_weight'],
                                    attributes=attr_weight),
                anchor_objective=dict(reference='starting semantic decoder on same path and latent',
                                      rgb_mse=1., attributes=attr_weight))
    for s in specs:
        name = s['name']
        read_endpoint(source, name, source_id, settings, parent['scene_records'][name])
    if args.dry_run:
        print('source', source_id, 'steps', total,
              'scheduled', dict(Counter(f'{path}/q{tier}' for _, path, tier in cycle*args.rounds)))
        return
    if args.resume:
        if read(out/'plan.json') != spec:
            raise ValueError('resume configuration differs')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', spec)

    device = device_for(args.device)
    seed_all(settings.seed)
    torch.set_num_threads(settings.cpu_threads)
    model.to(device).eval().requires_grad_(False)
    objective = PerceptualImageObjective('mse_ssim', weights['ssim_weight'], device)
    entries = {}
    for s in specs:
        if s['role'] == 'train':
            scene = endpoint_scene(s, parent, model, out, stream_images=True)
            cached = validation_batches(model, scene, cache_frozen_inputs(model, scene, None))
            entries[s['name']] = (scene, cached, training_cache(model, scene, cached, settings.snr, settings.seed))
            print(f'{scene.name}: cached fixed transmitters and four starting-decoder targets', flush=True)
    decoder = model.semantic.semantic_decoder.requires_grad_(True)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=args.lr)
    latest = out/'checkpoints/latest.pt'
    log = out/'metrics/loss.jsonl'
    log.parent.mkdir(exist_ok=True)
    progress = dict(step=0, cycles={})
    if args.resume and latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if saved['plan'] != spec:
            raise ValueError('checkpoint plan mismatch')
        model.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
        progress = saved['progress']
    step = progress['step']
    if args.resume and log.exists():
        lines = log.read_text(encoding='utf8').splitlines()[:step]
        if len(lines) != step:
            raise ValueError('training log is shorter than its checkpoint')
        log.write_text(''.join(f'{line}\n' for line in lines), encoding='utf8')
    cycles = {name: RefinementViewCycle([str(c.image_name) for c in scene.cameras], settings.seed,
                                      name, FAMILY, progress['cycles'].get(name))
              for name, (scene, _, _) in entries.items()}
    if digest_frozen(model) != spec['frozen_sha256']:
        raise RuntimeError('frozen state changed before adaptation')

    def monitor(step):
        if step == 0 or step >= total or step % (args.validate_every_rounds*len(cycle)):
            return
        for name, (scene, cached, _) in entries.items():
            folder = out/'evaluation'/f'monitor_{step:06d}'/name
            baseline_path = source/'evaluation/mixed_end'/name/'summary.json'
            evaluate(model, scene, cached, settings, folder, 'validation', read(baseline_path), source_id)

    monitor(step)
    for i in range(step, total):
        name, path, tier = cycle[i % len(cycle)]
        scene, _, cache = entries[name]
        start_time = time.perf_counter()
        cameras = [scene.cameras[j] for j in cycles[name].next(settings.views_per_step)]
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = update(model, scene, cache, path, tier, cameras, settings, scales,
                               objective, i+1, attr_weight)
        norm = torch.nn.utils.clip_grad_norm_(decoder.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        step = i+1
        append_json(log, dict(step=step, scene=name, path=path, tier=tier, loss=float(loss),
                              grad_norm=float(norm), seconds=time.perf_counter()-start_time,
                              views=[str(c.image_name) for c in cameras], **metrics))
        if step == 1 or step % 10 == 0:
            print(f'{step}/{total} {name} {path} q{tier} loss={float(loss):.7f}', flush=True)
        if step == 1 or step % len(cycle) == 0:
            if digest_frozen(model) != spec['frozen_sha256']:
                raise RuntimeError('a frozen module changed during adaptation')
            progress = dict(step=step, cycles={name: c.state_dict() for name, c in cycles.items()})
            save(latest, model, optimizer, progress, spec, scales)
        monitor(step)
    save(out/'checkpoints/final.pt', model, optimizer, progress, spec, scales)
    entries.clear()
    del cycles
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    for s in specs:
        scene = endpoint_scene(s, parent, model, out, stream_images=True)
        cached = validation_batches(model, scene, cache_frozen_inputs(model, scene, None))
        baseline = read(source/'evaluation/final'/scene.name/'summary.json')
        evaluate(model, scene, cached, settings, out/'evaluation/test'/scene.name, 'test', baseline, source_id)
        del scene, cached
    json_write(out/'complete.json', dict(status='complete', step=total, codec_id=model.identity(),
                                        frozen_sha256=digest_frozen(model)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('run', 'out', 'manifest', 'digital-python'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--rounds', type=int, default=25)
    parser.add_argument('--validate-every-rounds', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if min(args.rounds, args.validate_every_rounds, args.lr) <= 0 or not math.isfinite(args.lr):
        parser.error('round counts and learning rate must be positive')
    run(args)
