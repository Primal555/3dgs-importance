"""从同一语义权重分别重训普通双分支和发送端方向保护 q1。"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch
from torch.nn.functional import pad

from . import progressive_attribute_experiment as channel
from .channel_host_memory import ChannelHost
from .cli import device_for, seed_all
from .data import read_ply
from .displacement_experiment import base_args
from .modular_checkpoint import restore_rng
from .online_geometry_scene import BLOCK
from .online_geometry_training import read, write
from .optimization import preserved_rng
from .progressive_attribute_channel import (LayerConfig, LayeredAttributeCodec, configure_stage,
                                            frozen_digest, state_digest)
from .q1_direction_evaluation import evaluate, compare
from .q1_direction_link import GeometryBank
from .q1_direction_training import calibrate_wire, update, visits
from .refinement_views import RefinementViewCycle
from .render_validation import append_json
from .semantic_attribute_codec import fit_loss_scales
from .stable_raster import stable_rasterization
from .successive_multiscene_inputs import make_scene
from .value_experiment import codec


TRAIN = ('truck', 'playroom', 'bonsai')
HOLDOUT = 'drjohnson'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    base_args(p)
    for name in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'semantic-checkpoint'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--arm', choices=('control', 'direction'), required=True)
    p.add_argument('--geometry-draws', type=int, default=4)
    p.add_argument('--render-blocks', type=int, default=64)
    p.add_argument('--eval-blocks', type=int, default=96)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--memory-fraction', type=float, default=.93)
    p.add_argument('--cpu-cache', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p


def prepare(options):
    if (not 0 < options.memory_fraction <= 1 or min(options.render_blocks, options.eval_blocks) < 1
            or not 1 <= options.geometry_draws < 1000 or not 0 <= options.seed < 1000000):
        raise ValueError('收包数、批量、种子或显存配置无效')
    out = options.out/options.arm
    params = ['--out', str(out), '--train-scenes', *TRAIN, '--three-tier-scratch',
              '--attribute-context', '--stable-context-render', '--wire-repair', '--spatial-content',
              '--spatial-variant', 'split', '--through-tier', '1', '--no-lpips',
              '--bootstrap-steps', '12000', '--bootstrap-finite-steps', '2400',
              '--render-steps', '750', '--render-finite-steps', '150', '--neighbor-steps', '0',
              '--attribute-weight', '.02', '--local-response-weight', '.1', '--seed', str(options.seed)]
    if options.dry_run:
        params += ['--dry-run']
    else:
        out.mkdir(parents=True, exist_ok=True)
        manifest = read(options.manifest)
        manifest['root'] = str(options.root.resolve())
        mapped = out/'scenes.json'
        if mapped.exists() and read(mapped) != manifest:
            raise ValueError('输出目录的场景清单不一致')
        write(mapped, manifest)
        options.manifest = mapped
        params += ['--semantic-checkpoint', str(options.semantic_checkpoint), '--manifest', str(mapped)]
    args = channel.parser().parse_args(params)
    semantic, source, plan = channel.prepare(args)
    cfg = replace(LayerConfig(**plan['channel']), learned_q1_direction=options.arm == 'direction')
    plan['channel'] = cfg.to_dict()
    for key in ('digital_python', 'digital_device'):
        plan['settings'].pop(key, None)
    for key in ('paired', 'readout', 'strata'):
        plan['attribute_context'].pop(key, None)
    plan['local_response'].update(
        target='frozen clean semantic decode at source XYZ16 on the retained set',
        gradient_probe='weighted local response and baseline gradients at recovered latent on sampled AWGN bootstrap visits')
    plan.update(experiment='q1_direction_end_to_end_v1', arm=options.arm,
                cost_protocol='actual JSCC waveform counts per delivery including geometry and gains',
                selection='fixed last step, validation on training scenes, test all four scenes once',
                cache='frozen semantic inputs and geometry observations, live gains and fresh attribute AWGN',
                link=dict(geometry_draws=options.geometry_draws, render_blocks=options.render_blocks,
                          eval_blocks=options.eval_blocks, snr_db=10., attribute_uses=8,
                          finite='attribute noiseless, same noisy geometry and gain channel',
                          mixed='one full mask per bootstrap block pass, fresh masks during render',
                          receiver='received coordinates, received gains and noisy symbols only'),
                direction=dict(enabled=cfg.learned_q1_direction, rank=4, max_amplitude=2.,
                               energy='per active point after RMS', auxiliary_weight=0.,
                               labels='none', audit='post-training, train cameras only'))
    args.render_blocks, args.eval_blocks = options.render_blocks, options.eval_blocks
    args.render_grad_limit = plan['render_stability']['render_parameter_grad_limit']
    return args, semantic, source, plan


def load_scene(spec, source, model, host, out):
    record = source['scene_records'][spec['name']]
    opts = argparse.Namespace(**source['plan']['settings'])
    opts.photo_pool = host.photos
    opts.stream_camera_images = True
    for name in ('resolution', 'images', 'white_background', 'blocks_per_batch', 'views_per_step'):
        setattr(opts, name, record[name])
    opts.validation_views = len(record['validation_view_names'])
    opts.test_views = len(record['test_view_names'])
    opts.net_bits_per_use = 2.  # 旧 Scene 构造函数的参数。交付只用 JSCC 实际波形账本。
    raw, degree = read_ply(spec['ply'])
    scene = make_scene(spec, raw, degree, model, opts, out, old=record)
    if host.directory:
        scene.reference.max_cache_bytes = host.reference_limit
        host.photos.clear()
    return scene


def tensor_cache(cache, device):
    tensors = cache['training_batches']
    return torch.cat([pad(x, (0, 0, 0, BLOCK-x.size(1))) if x.size(1) != BLOCK else x
                      for x in tensors]).to(device)


def train(model, geometry, scenes, args, options, plan, host, saved):
    out = Path(args.out)
    device = model.attr_mean.device
    scales = fit_loss_scales([s.raw for s in scenes])
    if saved and saved['loss_scales'] != scales:
        raise ValueError('续训属性统计变化')
    caches, banks = {}, {}
    for i, scene in enumerate(scenes):
        frozen = host.cached_scene(model, scene, plan['semantic_slot'], True,
                                    lambda: channel.cache_scene(model, scene, local_response=True))
        caches[scene.name] = tensor_cache(frozen, 'cpu' if options.cpu_cache else device)
        banks[scene.name] = GeometryBank(geometry, scene, args.seed, i, options.geometry_draws)
        del frozen
    progress = saved['progress'] if saved else dict(step=0, phase_index=0, phase_step=0, cycles={})
    log = out/'metrics.jsonl'
    if log.exists():
        lines = log.read_text(encoding='utf8').splitlines(keepends=True)
        if len(lines) < progress['step']:
            raise ValueError('训练记录少于存档步数')
        log.write_text(''.join(lines[:progress['step']]), encoding='utf8')
    if saved:
        restore_rng(saved['rng'])
    for pi, phase in enumerate(plan['schedule']):
        if pi < progress['phase_index']:
            continue
        name = phase['phase']
        optimizer = configure_stage(model, 1, phase['lr'])
        if saved and pi == progress['phase_index']:
            optimizer.load_state_dict(saved['optimizer'])
        if pi != progress['phase_index']:
            progress.update(phase_index=pi, phase_step=0, cycles={})
        if 'frozen' not in progress:
            progress['frozen'] = frozen_digest(model)
        if frozen_digest(model) != progress['frozen']:
            raise ValueError('冻结的语义或增强层参数发生变化')
        cycles = {s.name: RefinementViewCycle(s.record['train_view_names'], args.seed, s.name, pi,
                                              progress['cycles'].get(s.name)) for s in scenes}

        def save(label='latest'):
            progress['cycles'] = {k: v.state_dict() for k, v in cycles.items()}
            channel.save(out/'checkpoints'/f'{label}.pt', model, optimizer, progress, plan, scales)

        if 'wire' not in progress:
            progress['wire'] = calibrate_wire(model, scenes, caches, banks, scales, args)
            write(out/'wire_calibration.json', progress['wire'])
            save()
        model.wire_weight = progress['wire']['weight']
        sequence = visits(phase, len(scenes))

        def validate(step):
            last = step == phase['steps']
            if not step or not (last or (step in plan['bootstrap_validation_steps'] if name == 'bootstrap'
                                         else step % args.validate_every == 0)):
                return
            save()
            if last:
                save('layer_01_bootstrap' if name == 'bootstrap' else 'layer_01')
            folder = out/'validation'/f"{progress['step']:06}"
            with preserved_rng(device):
                for i, s in enumerate(scenes):
                    host.headroom('validation', progress['step'], scenes)
                    for mixed in ((False, True) if last else (False,)):
                        evaluate(model, geometry, s, args, folder, test=False, mixed=mixed, index=i,
                                 cache=caches[s.name] if last and name == 'render' else None)

        validate(progress['phase_step'])
        for step in range(progress['phase_step']+1, phase['steps']+1):
            if step == 1 or step % (100 if name == 'bootstrap' else 5) == 0:
                host.headroom(name, progress['step'], scenes)
                host.check_gpu(progress['step'], save)
            visit, index = divmod(step-1, len(scenes))
            scene = scenes[index]
            ids = cycles[scene.name].next(args.views_per_step)
            start = time.monotonic()
            stats = update(model, optimizer, scene, caches[scene.name], banks[scene.name],
                           [scene.cameras[i] for i in ids], scales, args, name, visit+1, sequence[visit])
            progress.update(step=progress['step']+1, phase_step=step)
            elapsed = time.monotonic()-start
            append_json(log, dict(step=progress['step'], phase=name, phase_step=step, scene=scene.name,
                                  views=[int(i) for i in ids], seconds=elapsed, **stats))
            if step == 1 or step % (100 if name == 'bootstrap' else 5) == 0:
                print(f"{progress['step']}/{plan['total_updates']} {scene.name} {name} "
                      f"loss={stats['loss']:.6g} grad={stats['grad_norm']:.5g} {elapsed:.3f}s", flush=True)
            if step % args.save_every == 0:
                save()
            validate(step)
    if progress['step'] != plan['total_updates'] or frozen_digest(model) != progress['frozen']:
        raise RuntimeError('训练步数或冻结权重与计划不符')
    save('final')


def run(options):
    args, semantic, source, plan = prepare(options)
    if options.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    device = device_for(options.device)
    if device.type != 'cuda':
        raise ValueError('完整实验需要 CUDA 渲染器')
    torch.cuda.set_per_process_memory_fraction(options.memory_fraction, device.index)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(args.cpu_threads)
    out = Path(args.out)
    specs = plan['selected_scenes']
    if ([(s['name'], s['role']) for s in specs] != [(n, 'train') for n in TRAIN]+[(HOLDOUT, 'heldout')]
            or semantic.cfg.block_size != BLOCK or semantic.cfg.morton_bits != 16):
        raise ValueError('需要语义主线的三个训练场景、留出 DrJohnson 和 XYZ16 Morton 块')
    host = ChannelHost(out, device=device, memory_fraction=options.memory_fraction)
    host.headroom('loading')
    host.check_gpu(0)
    options.phase = 'check'
    geometry, _, records, _, _, identity = codec(options, ('truck', 'playroom'))
    for scene, rec in records.items():
        if any(plan['scene_records'][scene][k] != v for k, v in rec.items() if k != 'ply_sha256'):
            raise ValueError(f'{scene} 的语义场景与坐标底座不匹配')
    seed_all(args.seed)
    model = LayeredAttributeCodec(semantic, LayerConfig(**plan['channel'])).to(device)
    plan['common_init'] = state_digest({k: v for k, v in model.state_dict().items()
                                        if not k.startswith('direction_sender.')})
    plan['geometry'] = identity
    plan['runtime'] = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    plan = json.loads(json.dumps(plan))
    path = out/'plan.json'
    if path.exists():
        if not options.resume or read(path) != plan:
            raise ValueError('续训计划、代码配置或模型版本不一致')
        if (out/'complete.json').exists():
            return
    else:
        write(path, plan)
    saved = None
    latest = out/'checkpoints/latest.pt'
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if saved['plan'] != plan or saved['family'] != plan['version']:
            raise ValueError('断点与本实验不匹配')
        model.load_state_dict(saved['state'])
    with stable_rasterization(plan['render_stability']['bin_budget_bytes']):
        scenes = [load_scene(spec, source, model, host, out) for spec in specs[:-1]]
        train(model, geometry, scenes, args, options, plan, host, saved)
        host.release(scenes)
        scenes.append(load_scene(specs[-1], source, model, host, out))
        results = {}
        for i, scene in enumerate(scenes):
            for mixed in (False, True):
                row = evaluate(model, geometry, scene, args, out/'test', test=True, mixed=mixed, index=i)
                results[f"{scene.name}/{row['layout']}"] = {k: v for k, v in row.items() if k != 'per_trial_view_mse'}
    write(out/'complete.json', dict(step=plan['total_updates'], codec=model.identity(), results=results))


def paired_report(root):
    paths = [root/name for name in ('control', 'direction')]
    if not all((p/'complete.json').is_file() for p in paths):
        return
    a, b = [read(p/'plan.json') for p in paths]
    for plan in (a, b):
        plan['channel'].pop('learned_q1_direction', None)
        for key in ('direction', 'arm'):
            plan.pop(key)
        plan['settings'].pop('manifest', None)
    if a != b:
        raise ValueError('两组初始化、设备、训练计划或坐标权重不同，不能配对')
    delta = compare(*(read(p/'complete.json')['results'] for p in paths))
    write(root/'paired.json', dict(definition='direction minus control, dB', delta=delta))


if __name__ == '__main__':
    options = parser().parse_args()
    run(options)
    if not options.dry_run:
        paired_report(options.out)
