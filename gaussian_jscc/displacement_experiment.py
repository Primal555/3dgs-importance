"""在原三轮信号上配对训练最细三层的位移网络。"""
import argparse
import copy
import math
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

from .displacement_cooperation import DisplacementCooperation, leaf_errors
from .online_geometry_bundle import restore
from .online_geometry_scene import packet, sources
from .online_geometry_training import append, digest, load, read, visit, write
from .vector_displacement import VectorDisplacement


def frozen_base(args, device):
    checkpoint = load(args.source)
    plan = checkpoint['plan']
    if (checkpoint['stage'] != 'render' or checkpoint['step'] !=
            sum(plan[k+'_steps'] for k in ('codec', 'receiver', 'render')) or
            digest(args.initial) != plan['initial_sha256']):
        raise ValueError('需要同一套坐标初始权重和完成渲染的检查点')
    model, attribute, records = restore(args.initial, device)
    if attribute.identity() != plan['attribute_id'] or list(records) != plan['scenes']:
        raise ValueError('属性或场景不一致')
    model.load_state_dict(checkpoint['geometry'])
    model.eval().requires_grad_(False)
    return model, attribute, records, SimpleNamespace(**plan), checkpoint['step']


def make_arms(device):
    point = DisplacementCooperation(False).to(device)
    group = copy.deepcopy(point)
    group.sender.shared = group.receiver.shared = True
    return {'point': point, 'group': group}


def install(model, module):
    model.vector = module if isinstance(module, VectorDisplacement) else None
    model.cooperation = None if model.vector is not None else module


def vector_optimizer(module, lr, feature_lr):
    return torch.optim.AdamW([
        dict(params=[*module.sender.parameters(), *module.receiver.parameters()], lr=lr),
        dict(params=[*module.features.parameters(), *module.embeddings.parameters()], lr=feature_lr)
    ], weight_decay=0.)


def update(model, scene, spec, packet_, module, optimizer=None, *, render_backward=None):
    if render_backward is not None and optimizer is None:
        raise ValueError('渲染梯度只用于训练')
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    install(model, module)
    with torch.set_grad_enabled(optimizer is not None):
        rx = model(packet_.points, packet_.counts, scene.geom, packet_.gains, spec.snr, spec.draw)
        ref = rx.unit.new_tensor(packet_.points)
        span = scene.geom.span.to(ref)
        target = ref*span + scene.geom.lower.to(ref)
        error = (rx.xyz(rx.unit)-target).square().sum(1)
        local = leaf_errors(rx.unit, ref, span, packet_.counts)
        loss = torch.log1p(local.mean()/(span/65535.).square().sum().clamp_min(1.e-20))
        if not torch.isfinite(loss):
            raise FloatingPointError('位移损失异常')
        stats = dict(loss=loss.item(), leaf_rmse=local.mean().sqrt().item(),
                     world_rmse=error.mean().sqrt().item(), fields=rx.fields,
                     uses=sum(rx.fields.values()), estimated_snr=-10*math.log10(rx.power))
        if model.vector is not None:
            stats['vector'] = module.energy_report()
        if optimizer is not None:
            if render_backward is None:
                loss.backward()
            else:
                xyz = torch.log1p(error.mean()/(span/65535.).square().sum().clamp_min(1.e-20))
                stats.update(xyz_loss=xyz.item(), leaf_loss=stats['loss'])
                value = render_backward(packet_, rx, xyz, stats)
                if not torch.isfinite(value):
                    raise FloatingPointError('渲染损失异常')
                stats['loss'] = value.item()
            norms = [torch.nn.utils.clip_grad_norm_(g['params'], 1., error_if_nonfinite=True).item()
                     for g in optimizer.param_groups]
            stats['grad_norm'] = math.hypot(*norms)
            for name in ('sender', 'receiver'):
                params = getattr(module, name).parameters()
                norm = sum(p.grad.square().sum() for p in params if p.grad is not None)
                stats[name+'_grad'] = float(norm**.5)
            optimizer.step()
        else:
            stats['p99'] = float(error.quantile(.99).sqrt())
            stats['worst_1pct_mse'] = float(error.topk(max(1, len(error)//100)).values.mean())
    return stats


def paired(model, attr, scene, spec, config, arms, optimizers=None):
    p = packet(scene, attr, spec.start, spec.blocks, spec.layout, spec.snr, spec.draw,
               config.attribute_batch, attributes=False)
    stats = {name: update(model, scene, spec, p, module,
                          None if optimizers is None else optimizers[name])
             for name, module in arms.items()}
    fields = next(iter(stats.values()))['fields']
    if any(r['fields'] != fields for r in stats.values()):
        raise ValueError('各组实际复符号数不一致')
    for row in stats.values():
        row.pop('fields')
    return dict(**asdict(spec), points=len(p.points), fields=fields, arms=stats)


def check_identity(arms):
    # 同一冻结模型在 CUDA 上重复进行浮点归约，末几位也会波动。
    for name in arms.keys() - {'base'}:
        for key, reference in arms['base'].items():
            value = arms[name][key]
            match = (reference == value if key in ('uses', 'estimated_snr', 'fields') else
                     math.isclose(reference, value, rel_tol=2.e-5, abs_tol=1.e-7))
            if not match:
                raise ValueError(f'{name} 零修正与基线的 {key} 不匹配，{value} / {reference}')


@torch.no_grad()
def validate(args, model, attr, scenes, config, arms, done):
    # 基线只在第 0 步写一次。所有步骤使用完全相同的验证窗口、布局和标准噪声。
    variants = dict(base=None, **arms) if done == 0 else arms
    for i, scene in enumerate(scenes):
        for j in range(config.validation_windows):
            for db in config.validation_snr:
                spec = visit(scene, 'codec', 0, config, (i*16+j*16//config.validation_windows, db))
                row = paired(model, attr, scene, spec, config, variants)
                if done == 0:
                    check_identity(row['arms'])
                append(args.out/'validation.jsonl', dict(step=done, **row))
    print('validation', done, flush=True)


def save(out, plan, arms, opts, done):
    offsets = {f.name: f.stat().st_size for f in (out/'training.jsonl', out/'validation.jsonl')}
    state = dict(step=done, plan=plan, offsets=offsets,
                 arms={k: m.state_dict() for k, m in arms.items()},
                 optimizers={k: o.state_dict() for k, o in opts.items()})
    tmp = out/'saving.tmp'
    torch.save(state, tmp)
    tmp.replace(out/'latest.pt')
    if done == plan['steps'] or done % plan['render_every'] == 0:
        torch.save(state, tmp)
        tmp.replace(out/f'step_{done:06d}.pt')


def resume(out, plan, arms, opts):
    state = load(out/'latest.pt')
    if state['plan'] != plan or read(out/'plan.json') != plan:
        raise ValueError('续训配置不匹配')
    for name in arms:
        arms[name].load_state_dict(state['arms'][name])
        opts[name].load_state_dict(state['optimizers'][name])
    for name, length in state['offsets'].items():
        file = out/name
        if file.stat().st_size < length:
            raise ValueError('续训日志缺失')
        with file.open('r+b') as stream:
            stream.truncate(length)
    return state['step']


def run(args):
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, attr, records, config, start = frozen_base(args, device)
    scenes = list(sources(args.manifest, args.root, records))
    torch.manual_seed(config.seed)
    if args.vector:
        arms = {'vector': VectorDisplacement(model).to(device)}
        opts = {'vector': vector_optimizer(arms['vector'], args.lr, args.feature_lr)}
    else:
        arms = make_arms(device)
        opts = {k: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.) for k, m in arms.items()}
    plan = dict(version='displacement_cooperation_v1', source_sha256=digest(args.source),
                attribute_id=attr.identity(), start_step=start, start_plan=vars(config),
                steps=args.steps, lr=args.lr, render_every=args.render_every,
                validate_every=args.validate_every, save_every=args.save_every,
                trainable='third description of levels 0..2, sender and receiver',
                target='within-group displacement MSE in world units, log1p relative to XYZ16',
                arms=['point', 'group'], costs='window uses exclude attributes, same public layout as parent')
    if args.vector:
        plan.update(version='vector_displacement_v1', arms=['vector'], feature_lr=args.feature_lr,
                    trainable='levels 0..2, nonlinear features, joint 3-round encoder and decoder',
                    normalization='one energy budget for all complex symbols per live group')
    if args.resume:
        begin = resume(args.out, plan, arms, opts)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out/'plan.json', plan)
        begin = 0
        validate(args, model, attr, scenes, config, arms, 0)
    for i in range(begin, args.steps):
        t = time.monotonic()
        scene = scenes[i % len(scenes)]
        spec = visit(scene, 'codec', start+i, config)
        row = paired(model, attr, scene, spec, config, arms, opts)
        done = i+1
        if i == 0 and any(not a[k] > 0 for a in row['arms'].values()
                          for k in ('sender_grad', 'receiver_grad')):
            raise FloatingPointError('收发梯度缺失')
        row.update(step=done, seconds=time.monotonic()-t)
        if device.type == 'cuda':
            row['peak_cuda_mb'] = torch.cuda.max_memory_allocated()/2**20
        append(args.out/'training.jsonl', row)
        if done == begin+1 or done % 20 == 0:
            print(done, scene.name, round(spec.snr, 3),
                  *[round(a['leaf_rmse'], 8) for a in row['arms'].values()],
                  'sec', round(row['seconds'], 3), flush=True)
        if done % args.validate_every == 0 or done == args.steps:
            validate(args, model, attr, scenes, config, arms, done)
        if done == 1 or done % args.save_every == 0 or done % args.render_every == 0 or done == args.steps:
            save(args.out, plan, arms, opts, done)
    write(args.out/'complete.json', dict(step=args.steps, source_sha256=plan['source_sha256']))


def base_args(parser):
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('configs/attribute_context_three_scenes.json'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--lr', type=float, default=2.e-4)
    parser.add_argument('--vector', action='store_true', help='使用整组位移的三轮联合收发网络')
    parser.add_argument('--feature-lr', type=float, default=1.e-5)
    parser.add_argument('--save-every', type=int, default=250)
    parser.add_argument('--validate-every', type=int, default=500)
    parser.add_argument('--render-every', type=int, default=2000, help='保存可独立渲染的阶段权重')
    args = parser.parse_args()
    if (min(args.steps, args.save_every, args.validate_every, args.render_every) < 1 or
            args.steps > 1400000 or any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.feature_lr))):
        parser.error('训练步数或学习率无效')
    run(args)


if __name__ == '__main__':
    main()
