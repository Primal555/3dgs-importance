"""在同一个测试包上逐段开关码字修复，复核与归档一致的全开和全关结果。"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from .attribute_center_probe import measure
from .data import to_raw
from .displacement_evaluation import restore_context
from .modular_experiment import json_write
from .position_delivery import delivered_positions
from .progressive_attribute_joint import read_endpoint
from .progressive_attribute_snr_check import endpoint_scene
from .stable_raster import stable_rasterization


def cases(tier, conditioned):
    # 字符串依次对应最早的 8、接下来的 16、最后的 24 个复符号。
    for mask in range(2**tier):
        key = f'{mask:0{tier}b}'
        yield key, tuple(j for j, bit in enumerate(key, 1) if bit == '0'), conditioned
    if conditioned and tier > 1:
        yield 'without_prefix_input', (), False


def summarize(rows, tier):
    full, raw = '1'*tier, '0'*tier
    result = {}
    for field in ('source_psnr', 'photo_psnr', 'source_mse', 'photo_mse'):
        values = {key: fmean(r['scores'][key][field] for r in rows) for key in rows[0]['scores']}
        without = [full[:i]+'0'+full[i+1:] for i in range(tier)]
        result[field] = dict(values=values, full_minus_raw=values[full]-values[raw],
                             full_minus_disabled=[values[full]-values[key] for key in without])
    return result


@torch.no_grad()
def encode(model, scene, snr):
    model.set_scene_geometry(scene.geometry)
    device = next(model.parameters()).device
    packets = []
    for f, ids in zip(scene.groups, scene.group_ids, strict=True):
        f, active = f.to(device), (ids >= 0).to(device)
        q = active.long()*3
        xyz = delivered_positions(f[..., :3], q, model.cfg)
        z, gains = model.encode(model.semantic.encode(f, active), q, snr, xyz=xyz)
        packets.append((z.cpu(), gains.cpu(), active.cpu(), xyz.cpu()))
    return packets


@torch.no_grad()
def decode(model, scene, packets, tier, snr, seed, disabled, conditioned):
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    wire = model.wire_repair
    previous = wire.disabled_tiers, wire.repaired_prefix
    wire.disabled_tiers, wire.repaired_prefix = disabled, conditioned
    rows = []
    try:
        for z, gains, active, xyz in packets:
            # 保留发送时每批的形状和调用次数，复用原来的全长噪声槽。
            signal = z[..., :model.prefix_widths[tier]].to(device)
            active, xyz = active.to(device), xyz.to(device)
            obs = model.transmit(signal, snr, generator=generator)
            y, _ = model.receive(obs, gains[:, :tier].to(device), active.long()*tier, xyz, snr)
            pred = model.semantic.decode(y, active, xyz)
            rows.append(to_raw(pred[active], scene.geometry, model).cpu())
    finally:
        wire.disabled_tiers, wire.repaired_prefix = previous
    return torch.cat(rows)


def verify(scores, reference, tier):
    for key, expected in [('1'*tier, reference), ('0'*tier, reference['wire_ablation']['raw'])]:
        for metric in ('source_psnr', 'photo_psnr'):
            if not math.isclose(scores[key][metric], expected[metric], abs_tol=.002):
                raise ValueError(f'q{tier} {key} {metric} 未复现存档 {scores[key][metric]} / {expected[metric]}')


@torch.no_grad()
def audit_scene(run, label, spec, model, plan, settings, identity, out):
    name = spec['name']
    _, archive = read_endpoint(run, name, identity, settings, plan['scene_records'][name], label)
    scene = endpoint_scene(spec, plan, model, out, stream_images=True)
    photos = [c.original_image[:3].cpu() for c in scene.test_cameras]
    packets = encode(model, scene, settings.snr)
    result = {}
    for tier in (3, 2, 1):
        rows = []
        folder = out/name/f'q{tier}'
        for trial in range(settings.trials):
            ref = archive[tier, 'awgn', trial]
            path = folder/f'{trial}.json'
            if not path.exists():
                scores = {}
                for key, disabled, condition in cases(tier, model.layer_config.repaired_prefix):
                    raw = decode(model, scene, packets, tier, settings.snr, ref['seed'], disabled, condition)
                    scores[key] = measure(raw, scene, photos)
                    del raw
                verify(scores, ref, tier)
                json_write(path, dict(seed=ref['seed'], scores=scores,
                                      complex_uses=ref['accounting']['total_channel_uses']))
            row = json.loads(path.read_text())
            if row['seed'] != ref['seed']:
                raise ValueError('重放噪声种子与归档不一致')
            verify(row['scores'], ref, tier)
            rows.append(row)
            print(name, tier, trial, {k: round(v['photo_psnr'], 5) for k, v in row['scores'].items()}, flush=True)
        result[str(tier)] = summarize(rows, tier)
        json_write(folder/'summary.json', result[str(tier)])
    return result


def run_audit(checkpoint, out):
    run = checkpoint.resolve().parent.parent
    if out.resolve().is_relative_to(run) or run.is_relative_to(out.resolve()):
        raise ValueError('诊断结果单独保存')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    plan = saved['plan']
    settings = argparse.Namespace(**(plan.get('evaluation') or plan['settings']))
    torch.set_num_threads(settings.cpu_threads)
    model = restore_context(saved, {}, torch.device('cuda'), through=3)
    step = saved['progress']['step']
    label = 'final' if step == plan['total_updates'] else 'primary_test'
    identity = model.identity()
    manifest = dict(version=1, codec_id=identity, step=step, label=label,
                    scenes=[s['name'] for s in plan['selected_scenes']], snr=settings.snr,
                    trials=settings.trials, seed=settings.seed, scope='test',
                    condition='reliable XYZ16 and block scales, replay archived AWGN, no training',
                    order='oldest to newest segment, 1 enables repair, 0 keeps noisy symbols')
    if out.exists() and json.loads((out/'plan.json').read_text()) != manifest:
        raise ValueError('诊断目录的权重或测试条件不同')
    json_write(out/'plan.json', manifest)
    print('audit', manifest, flush=True)
    results = {}
    with stable_rasterization(plan['render_stability']['bin_budget_bytes']):
        for spec in plan['selected_scenes']:
            results[spec['name']] = audit_scene(run, label, spec, model, plan, settings, identity, out)
    json_write(out/'complete.json', dict(plan=manifest, results=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run_audit(args.checkpoint, args.out)
