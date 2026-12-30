"""固定布局和相同噪声，分别测量位移在属性解码、最终落点上的影响。"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

from .data import Geometry
from .displacement_cooperation import leaf_errors
from .displacement_experiment import base_args, frozen_base, install, make_arms
from .vector_displacement import VectorDisplacement
from .modular_config import ModularCodecConfig
from .online_geometry import tree_sizes, upper_batch
from .online_geometry_scene import BLOCK, decoded_scene, packet, sources
from .online_geometry_training import digest, load, psnr, read, render, visit, write
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_FAMILY, THREE_RATES
from .semantic_attribute_codec import SemanticAttributeCodec


def context_endpoint(path, records, device, *, through=3):
    state = load(path)
    return restore_context(state, records, device, through=through)


def restore_context(state, records, device, *, through):
    """Validate the trained prefix separately from the maximum rate supported by the architecture."""
    from .conditional_attribute_decoder import VERSION as CONDITIONAL
    p = state['plan']
    channel = LayerConfig(**p['channel'])
    step = state['progress']['step']
    if p['version'] == THREE_FAMILY:
        phases = [s for s in p['schedule'] if s['stage'] <= through]
        ready = ([s['stage'] for s in phases if s['phase'] == 'render'] == list(range(1, through+1))
                 and phases[-1]['phase'] == 'render' and step == sum(s['steps'] for s in phases)
                 and (through != 3 or step == p['total_updates']) and p['settings']['snr'] == 10.)
    elif p['version'] == 'progressive_attribute_context_alternating_v1':
        ready = (through == 3 and p['evaluation']['snr'] == 10. and p.get('clean_photo_supervision')
                 and step in (p['primary_test_step'], p['total_updates']))
    elif p['version'] == CONDITIONAL:
        ready = (through == 3 and channel.conditional_decoder and step == p['total_updates'] == 1800
                 and p['settings']['snr'] == 10.)
    else:
        ready = False
    if (through not in (1, 2, 3) or state['family'] != p['version'] or not ready or
            not channel.attribute_context or not channel.wire_repair or channel.rates != THREE_RATES):
        raise ValueError(f'需要完成 q{through} 渲染并启用码字和属性邻域恢复的检查点')
    return restore_attribute_state(state, records, device)


def restore_attribute_state(state, records, device):
    """调用者先核对阶段，再按相同的场景记录和结构恢复权重。"""
    p = state['plan']
    channel = LayerConfig(**p['channel'])
    for name, reference in records.items():
        scene = p['scene_records'][name]
        for key, value in reference.items():
            if key == 'ply_sha256' and key not in scene:
                continue  # sources() checks this directly against the original PLY.
            if scene[key] != value:
                raise ValueError(f'新属性模型的 {name} {key} 与坐标组不一致')
    slot = p['semantic_slot']
    cfg = ModularCodecConfig.from_dict(slot['config'])
    if cfg.block_size != BLOCK or cfg.position_delivery != 'quantized' or cfg.position_bits != 16:
        raise ValueError('属性交付需要相同的计算块和 XYZ16')
    attr = LayeredAttributeCodec(SemanticAttributeCodec(slot['arm'], cfg), channel)
    attr.load_state_dict(state['state'])
    return attr.to(device).eval().requires_grad_(False)


def snapshot(path, source_hash, device, model=None):
    if path is None:
        return 0, {'base': None}
    ck = load(path)
    version = ck['plan']['version']
    if (version not in ('displacement_cooperation_v1', 'vector_displacement_v1', 'vector_render_v1')
            or ck['plan']['source_sha256'] != source_hash):
        raise ValueError('位移模型和坐标起点不一致')
    if version == 'displacement_cooperation_v1':
        arms = make_arms(device)
    else:
        names = ('relative', 'render') if version == 'vector_render_v1' else ('vector',)
        arms = {name: VectorDisplacement(model).to(device) for name in names}
    for name, module in arms.items():
        module.load_state_dict(ck['arms'][name])
        module.eval().requires_grad_(False)
    return ck['step'], arms


def neighbor_change(attr, p, rx, scene, xyz):
    # 用传输后的行号计算有向邻接集合。保留同一批实际存在的候选，排除自身和填充。
    counts = torch.as_tensor(p.counts, device=xyz.device)
    mask = torch.arange(BLOCK, device=xyz.device)[None, :] < counts[:, None]
    rows = torch.nonzero(mask, as_tuple=True)
    tiers = p.tiers.new_zeros(mask.shape)
    tiers[rows] = p.tiers
    original, received = [xyz.new_zeros((*mask.shape, 3)) for _ in range(2)]
    original[rows], received[rows] = xyz, rx.unit
    frame = Geometry(rx.frame[:3], rx.frame[3:], 16)
    totals = []
    for i in range(0, len(mask), 16):
        sl = slice(i, i+16)
        live, q = mask[sl], tiers[sl]
        attr.neighbor.set_scene_geometry(scene.geom)
        src, valid, _ = attr.neighbor.neighborhood(original[sl], live)
        attr.neighbor.set_scene_geometry(frame)
        dst, dst_ok, _ = attr.neighbor.neighborhood(received[sl], live)
        # 第一个槽由 ChannelSpatialDenoiser 固定为自己。
        src, dst = src[..., 1:], dst[..., 1:]
        valid, dst_ok = valid[..., 1:], dst_ok[..., 1:]
        hit = ((src[..., None] == dst[:, :, None, :]) & dst_ok[:, :, None, :]).any(-1)
        pair = valid & (q[..., None] == 1) & (q.gather(1, src.flatten(1)).view_as(src) == 2)
        changed = (src[:, :, 0] != dst[:, :, 0]) & valid[:, :, 0]
        totals.append(torch.stack([changed.sum(), valid[:, :, 0].sum(), (valid & ~hit).sum(),
                                   valid.sum(), (pair & ~hit).sum(), pair.sum()]))
    keys = ('changed_first', 'has_neighbor', 'lost', 'edges', 'lost_q1_to_q2', 'q1_to_q2')
    return dict(zip(keys, torch.stack(totals).sum(0).tolist()))


def reference_views(scene, spec, device, *, objective=None, only_spec=False):
    lookup, ref = scene.views(selected=spec.views) if only_spec else scene.views()
    views = []
    for name in spec.views:
        cam = lookup[name]
        with Image.open(cam.photo_path) as img:
            pic = img.convert('RGB').resize((cam.image_width, cam.image_height))
            photo = torch.as_tensor(np.asarray(pic, dtype=np.float32)/255., device=device).permute(2, 0, 1)
        views.append((name, cam, photo))

    def metrics(raw):
        values = []
        for name, cam, photo in views:
            img = render(raw, cam, scene.degree, scene.record['white_background'])
            src = ref.get(cam, device)
            row = dict(name=name, source_psnr=psnr(img, src), photo_psnr=psnr(img, photo),
                       source_photo_psnr=psnr(src, photo))
            if objective is not None:
                mse, structure = objective.components(img, src)
                row.update(source_mse=float(mse), structure_error=float(structure),
                           photo_mse=float((img.double()-photo.double()).square().mean()))
            values.append(row)
        result = {k: mean(v[k] for v in values) for k in values[0] if k != 'name'}
        return dict(**result, views=values)
    return metrics


def split_effects(actual, repaired, measure):
    return dict(attribute_only=measure(torch.cat((actual[:, :3], repaired[:, 3:]), 1)),
                position_only=measure(torch.cat((repaired[:, :3], actual[:, 3:]), 1)),
                relative=measure(repaired))


def real_cost(p, rx):
    fields = dict(rx.fields, attributes=p.attribute_uses)
    if p.attribute_uses != int(p.tiers.new_tensor(THREE_RATES)[p.tiers].sum()):
        raise ValueError('实际属性复符号数不匹配')
    return fields


def split_relative_errors(actual, corrected, counts):
    """以完全纠正位移的坐标为参照，只替换第 1～3 层或第 4～8 层。"""
    sizes, _ = tree_sizes(counts)
    if actual.shape != corrected.shape or actual.shape != (int(sizes.sum()), 3):
        raise ValueError('分层诊断的坐标和保留点数量不符')
    # 各个 1、2、4、8 点小组内部的三层位移按点求和为零。
    # 组内共有的误差只来自其余五层，corrected 已保留实收中心和场景范围。
    owner = np.repeat(np.arange(len(sizes)), sizes)
    slot = np.arange(len(owner)) - (sizes.cumsum() - sizes)[owner]
    rows = torch.as_tensor(owner, device=actual.device)
    idx = torch.as_tensor(8*owner+slot, device=actual.device)
    error = actual-corrected
    buf = error.new_zeros((8*len(sizes), 3)).index_copy(0, idx, error)
    shared = (buf.view(-1, 8, 3).sum(1)/error.new_tensor(sizes)[:, None])[rows]
    return {'correct_1_3': corrected + shared, 'correct_4_8': actual - shared}


def inspect(model, attr, p, scene, spec, config, measure, rx, diagnostics, *, split_bands=False):
    xyz = rx.unit.new_tensor(p.points)
    span = scene.geom.span.to(xyz)
    origin = scene.geom.lower.to(xyz)
    err = (rx.xyz(rx.unit) - (origin+span*xyz)).norm(dim=1)
    actual = decoded_scene(attr, p, rx, config.attribute_batch)
    result = dict(full=measure(actual), leaf_rmse=float(leaf_errors(rx.unit, xyz, span, p.counts).mean().sqrt()),
                  world_rmse=float(err.square().mean().sqrt()), p99=float(err.quantile(.99)),
                  neighbors=neighbor_change(attr, p, rx, scene, xyz))
    if diagnostics or split_bands:
        groups, _ = tree_sizes(p.counts)
        owner = torch.as_tensor(np.repeat(np.arange(len(groups))//32, groups), device=xyz.device)
        centers = upper_batch(p.points, p.counts, scene.geom)[0].reshape(-1, 3).to(xyz)
        hat = model.upper(p.points, p.counts, scene.geom, rx.frame, rx.power, spec.snr, spec.draw)[0]
        # 纠正相对位移时保留实收共享中心、场景边界、块增益和属性码字。
        unit = xyz+(hat-centers[:len(hat)])[owner]
        repaired = decoded_scene(attr, p, replace(rx, unit=unit), config.attribute_batch)
        if split_bands:
            for name, points in split_relative_errors(rx.unit, unit, p.counts).items():
                result[name] = measure(decoded_scene(attr, p, replace(rx, unit=points), config.attribute_batch))
            if not diagnostics:
                result['relative'] = measure(repaired)
                return result
        result.update(split_effects(actual, repaired, measure))
        exact = replace(rx, unit=xyz, frame=torch.cat((origin, span)))
        result['exact_xyz'] = measure(decoded_scene(attr, p, exact, config.attribute_batch))
    return result


def presentation(scene, index, config, trial, db):
    spec = visit(scene, 'render', 0, config, (16*index, db))
    # 每个场景共享相机和布局。不同试次使用不重叠的噪声种子段。
    return replace(spec, draw=spec.draw + 8192*trial)


def verify_replay(row, archive):
    if (row['fields'] != archive['fields'] or row['draw'] != archive['draw'] or
            row['layout'] != archive['layout'] or row['views'] != archive['views']):
        raise ValueError('归档验证的相机、布局、噪声或复信道使用次数不一致')
    full = row['arms']['base']['full']
    for key in ('source_psnr', 'photo_psnr'):
        if abs(full[key]-archive[key]) > .002:
            raise ValueError(f'归档画质复现失败，{key}')


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('全场景渲染需要 CUDA')
    torch.cuda.set_per_process_memory_fraction(.14 if args.dense_centers else .22)
    model, attr, records, config, start = frozen_base(args, device)
    model.fine.dense_grid = args.dense_centers
    if args.context:
        attr = context_endpoint(args.context, records, device)
    source_hash = digest(args.source)
    step, arms = snapshot(args.snapshot, source_hash, device, model)
    archive = {(d['scene'], d['snr']): d for d in
               map(json.loads, (args.source.parent/'validation.jsonl').read_text().splitlines())
               if d['stage'] == 'render' and d['step'] == start}
    plan = dict(version='displacement_render_v1', attribute_id=attr.identity(), source_sha256=source_hash,
                snapshot_sha256=digest(args.snapshot) if args.snapshot else None, step=step,
                context=bool(args.context), trials=args.trials, diagnostics=args.diagnostics,
                costs='actual I/Q pairs, public tier order and lengths, substitutions are diagnostics only')
    if args.dense_centers:
        plan['center_grid_factor'] = 4
    if args.split_bands:
        plan['split_bands'] = 'oracle offsets 1-3, 4-8, 1-8 with received centers, frame and attribute signal'
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/'plan.json').exists() and read(args.out/'plan.json') != plan:
        raise ValueError('评估配置发生变化')
    write(args.out/'plan.json', plan)
    snrs = sorted(config.validation_snr, reverse=True) if args.dense_centers else config.validation_snr
    for i, scene in enumerate(sources(args.manifest, args.root, records)):
        measure = reference_views(scene, presentation(scene, i, config, 0, 10.), device)
        for trial in range(args.trials):
            for db in snrs:
                path = args.out/f'{scene.name}_{trial}_{db:g}.json'
                if path.is_file():
                    continue
                spec = presentation(scene, i, config, trial, db)
                p = packet(scene, attr, spec.start, spec.blocks, spec.layout, db, spec.draw,
                           config.attribute_batch, attributes=True)
                parent = archive[scene.name, db]
                row = dict(scene=scene.name, step=step, snr=db, trial=trial, points=len(p.points),
                           draw=spec.draw, layout=spec.layout, views=list(spec.views), arms={})
                for name, adapter in arms.items():
                    install(model, adapter)
                    rx = model(p.points, p.counts, scene.geom, p.gains, db, spec.draw)
                    fields = real_cost(p, rx)
                    if fields != parent['fields'] or len(p.points) != parent['points']:
                        raise ValueError('交付预算和保留点数必须与坐标组一致')
                    row.update(fields=fields, uses=sum(fields.values()))
                    entry = inspect(model, attr, p, scene, spec, config, measure, rx, args.diagnostics,
                                    split_bands=args.split_bands)
                    if model.vector is not None:
                        entry['vector'] = model.vector.energy_report()
                    row['arms'][name] = entry
                    del rx
                if not args.context and not args.dense_centers and step == trial == 0:
                    verify_replay(row, parent)
                write(path, row)
                print(step, scene.name, db, trial,
                      {k: round(m['full']['photo_psnr'], 5) for k, m in row['arms'].items()},
                      'MB', round(torch.cuda.max_memory_allocated()/2**20), flush=True)
                del p
        del measure
    write(args.out/'complete.json', dict(step=step, trials=args.trials, arms=list(arms)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--context', type=Path)
    parser.add_argument('--diagnostics', action='store_true')
    parser.add_argument('--split-bands', action='store_true',
                        help='同包分别纠正第 1～3 层、第 4～8 层和全部八层相对位移')
    parser.add_argument('--dense-centers', action='store_true',
                        help='仅将共享中心精修的接收端积分间距减至原来的四分之一')
    parser.add_argument('--trials', type=int, default=1, choices=range(1, 33))
    run(parser.parse_args())
