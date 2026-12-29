"""用 G2 各档封存的信道权重构造实际 JSCC 收包、保护前缀和训练响应。"""
import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import torch

from .anchored_direction import AnchoredDirection
from .allocation import scene_fingerprint
from .block_direction import Segment
from .budgeted_allocation_evaluation import tier_hash
from .codeword_sensitivity import pixel_probes, pullback
from .context_allocation import stress_layout
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, specs_for
from .context_wire_calibration import Transmission
from .context_wire_experiment import receive, tiers
from .coordinated_direction import VERSION as COORDINATED, CoordinatedDirection
from .data import Geometry
from .displacement_evaluation import restore_context
from .displacement_experiment import base_args
from .execution_chunks import SceneChunks
from .independent_direction import LOCAL, pad_blocks
from .online_geometry_scene import BLOCK, decoded_scene, receiver_batches, sources
from .online_geometry_training import digest, load, read, write
from .paired_receiver import SNR
from .progressive_power import (
    ENDS, HOLDOUT, MODES, STAGES, TRAIN, VERSION, dense_segment, network, normalized_response,
    prefix_cue, section, transform)
from .spatial_protection import calibration
from .stable_raster import stable_rasterization
from .efficient_direction import EfficientDirection, VERSION as EFFICIENCY
from .value_experiment import codec, save


PARTIAL_ALPHA = .5


def check_weighting(stage, coordinated, partial):
    if partial and (not coordinated or stage not in (2, 3)):
        raise ValueError('部分归一化只用于固定倍率的 q2、q3 协调增强层')
    return {'point_alpha': PARTIAL_ALPHA} if partial else {}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'base', 'reference'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--stage', type=int, choices=STAGES, required=True)
    parser.add_argument('--scene', choices=(*TRAIN, HOLDOUT), required=True)
    parser.add_argument('--chunk', type=int, required=True)
    parser.add_argument('--coordinated', action='store_true')
    parser.add_argument('--partial-normalization', action='store_true')
    parser.add_argument('--anchored', action='store_true',
                        help='保存冻结前档的逐点波形和实际坐标收包，用于公共方向起点的配对渲染')
    parser.add_argument('--profile-chunks', action='store_true',
                        help='以指定分片为起点，分别测量解码和求导吞吐')
    return parser


def base_state(folder, stage, *, integrated=False):
    """核对阶段末步、训练身份以及先前各档的所有冻结权重。"""
    hashes, prior = [], None
    for level in range(1, stage+1):
        path = folder/f'layer_{level:02d}.pt'
        h = digest(path)
        if path.with_suffix('.sha256').read_text().strip() != h:
            raise ValueError(f'q{level} 底座文件校验失败')
        hashes.append(h)
        state = load(path)
        p = state['plan']
        if bool(p['channel'].get('joint_direction')) != integrated:
            raise ValueError('属性底座的方向保护配置与评估模式不一致')
        ready = sum(s['steps'] for s in p['schedule'] if s['stage'] <= level)
        if (p['channel'].get('spatial_variant') != 'split' or not p.get('surface_consistency')
                or p['settings']['train_scenes'] != list(TRAIN) or state['progress']['step'] != ready
                or p['channel']['rates'] != [0, 8, 24, 48] or p['settings']['snr'] != SNR):
            raise ValueError(f'需要同一版双分支 G2 的 q{level} 渲染末步')
        if prior is not None:
            allowed = tuple(f'{name}.{level-1}.' for name in
                            ('encoders', 'decoders', 'attribute_context', 'wire_repair.layers'))
            if integrated:
                allowed += (f'protection.{level-1}.',)
            if (prior['plan'] != p or prior['state'].keys() != state['state'].keys()
                    or any(not torch.equal(v, prior['state'][k]) for k, v in state['state'].items()
                           if not k.startswith(allowed))):
                raise ValueError('高档底座修改了先前的编码或恢复参数')
        prior = state
    return state, hashes


def frozen_prefix(out, hashes, through, device, *, coordinated=False, partial=None, anchored=None):
    bank, ids = [], []
    for stage in range(1, through+1):
        path = out/f'q{stage}'/'train'/'final.pt'
        ck = load(path)
        p = ck['plan']
        new = coordinated and stage > 1
        if new:
            if anchored is None:
                anchored = p.get('anchored', False)
            if (p.get('anchored', False) != anchored or
                    (anchored and (p.get('point_alpha') != PARTIAL_ALPHA or not p.get('render_steps')))):
                raise ValueError('公共方向、渲染校正与增强层前档不一致')
            if partial is None:
                partial = 'point_alpha' in p
            expected = check_weighting(stage, coordinated, partial)
            if p.get('point_alpha', 1.) != expected.get('point_alpha', 1.):
                raise ValueError('前档归一化指数与当前增强层不一致')
        if (p['version'] != (COORDINATED if new else VERSION) or p['stage'] != stage or p['base'] != hashes[:stage]
                or p['prefix'] != ids or ck['step'] != p['steps']):
            raise ValueError('保护前缀与当前 G2 底座或训练阶段不一致')
        if p.get('efficiency') and (p['efficiency'] != EFFICIENCY or p.get('anchored')
                                    or (stage > 1 and not new)):
            raise ValueError('保护效率目标与增强层结构不符')
        layer = (AnchoredDirection(stage) if anchored else CoordinatedDirection(stage)) if new else network(stage)
        if new and p.get('efficiency'):
            layer = EfficientDirection(stage)
        layer.load_state_dict(ck['model'])
        bank.append(layer.to(device).eval().requires_grad_(False))
        ids.append(digest(path))
    return bank, ids


def freeze(args, training, *, integrated=False):
    partial = getattr(args, 'partial_normalization', False)
    if getattr(args, 'anchored', False) and not (partial and args.coordinated):
        raise ValueError('公共方向起点实验使用协调增强层和半归一化')
    weighting = check_weighting(args.stage, args.coordinated, partial)
    if args.chunk < 1 or (training and args.scene not in TRAIN):
        raise ValueError('批量无效或试图使用留出场景训练')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    if integrated and (training or args.coordinated or partial):
        raise ValueError('联合训练的方向参数随各档信道检查点一起加载')
    state, hashes = (base_state(args.base, args.stage, integrated=True) if integrated
                     else base_state(args.base, args.stage))
    if args.coordinated and args.stage == 1:
        raise ValueError('新实验沿用已训练好的 q1')
    if integrated:
        bank, ids = [], []
    else:
        bank, ids = frozen_prefix(args.out, hashes, args.stage-int(training), args.device,
                                  coordinated=args.coordinated, partial=partial, anchored=getattr(args, 'anchored', False))
    args.phase = 'check'
    geo, _, records, config, _, identity = codec(args, SCENES[:2])
    name = args.scene
    item = next(x for x in read(args.manifest)['scenes'] if x['name'] == name)
    reference = records.get(name, state['plan']['scene_records'][name])
    record = dict(reference, ply_sha256=digest(args.root/item['ply']))
    if (name == HOLDOUT) != (item['role'] == 'heldout'):
        raise ValueError('场景角色错误')
    attr = restore_context(state, {name: record}, torch.device(args.device), through=args.stage)
    scene = next(sources(args.manifest, args.root, {name: record}, evaluation=not training))
    if scene_fingerprint(scene.raw[np.argsort(scene.order)]) != state['plan']['scene_records'][name]['fingerprint']:
        raise ValueError('输入 PLY 与 G2 版本不同')
    split = 'test' if name == HOLDOUT else 'validation'
    specs = specs_for(scene, split, config, 4, scenes=(*SCENES, 'bonsai'))
    plan = dict(version=COORDINATED if args.coordinated else VERSION, stage=args.stage,
                scene=name, base=hashes, prefix=ids, geometry=identity,
                checkpoint_step=state['progress']['step'], ply=record['ply_sha256'], snr_db=SNR,
                split=split, views=list(specs[0].views), draws=[v.draw for v in specs], batch=96,
                layout=args.layout, cost='按实际 JSCC 复信道使用次数，已知正档顺序和块长，保护参数零旁传')
    plan.update(weighting)
    if getattr(args, 'anchored', False):
        plan['anchored'] = True
    return geo, attr, scene, config, specs, bank, plan


def delivery(args, geo, attr, scene, config, specs, plan):
    stage, layout = args.stage, args.layout
    draw = specs[0].draw
    if layout == 'uniform':
        q = torch.full((len(scene.raw),), stage, dtype=torch.long)
    elif layout == 'mixed':
        # 与 G2 相同的孔洞、稀疏高档和聚集邻居采样。独立于已归档的 B80 和验证布局。
        plan['layout_seed'] = draw+5000000+stage
        q = stress_layout(scene, stage, plan['layout_seed'])
    elif layout == 'b80' and stage == 3 and args.scene in SCENES:
        q = tiers(scene, 'b80', args.reference)
    else:
        raise ValueError('布局不适用于当前场景或阶段')
    fields = AllocationUses(scene, q, 3).fields
    tx = Transmission(attr, scene, q, config.attribute_batch, plan['batch'])
    packet = tx.clean
    _, rx = receive(geo, attr, scene, tx, draw, fields)
    if not torch.equal(q[scene.order][tx.ids.cpu()], packet.tiers.cpu()):
        raise ValueError('码字和高斯行序不符')
    segments = [Segment.from_packet(packet.tiers, packet.counts, i) for i in range(1, stage+1)]
    costs = [(ENDS[i]-ENDS[i-1])*len(seg.rows)//2 for i, seg in enumerate(segments, 1)]
    if not all(costs) or sum(costs) != fields['attributes'] or packet.received.size(1) != ENDS[stage]:
        raise ValueError('分段预算与实际发包不符')
    plan.update(tier_hash=tier_hash(q), uses=sum(fields.values()), fields=fields, segments=costs,
                geometry_draw=draw, noise_power=float(rx.power))
    return tx, rx, segments[-1]


@torch.no_grad()
def training_probes(attr, tx, rx, scene, bank, segment, plan, chunk, *, profile=False):
    stage = plan['stage']
    sl = section(stage)
    raw = tx.clean
    n = len(segment.rows)
    count = plan['probes']
    draws = plan['training_draws']
    z = raw.received
    device = z.device
    rng = torch.Generator(device=device).manual_seed(plan['projection_seed'])
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    cameras, _ = scene.views(selected=plan['training_views'])
    views = [cameras[k] for k in plan['training_views']]
    # 只保留本段的有符号雅可比。旧段先投影成标量，避免在显存中保存全宽矩阵。
    total = len(draws)*count
    current = torch.empty(n, total, sl.stop-sl.start)
    previous = torch.zeros(n, total)
    trace = torch.zeros(n, dtype=torch.float64)
    sent = transform(z, raw.tiers, raw.counts, bank, None, chunk)
    offsets = [0]+segment.counts.cumsum(0).cpu().tolist()
    start = time.monotonic()
    decode = SceneChunks(device, 'decode', chunk, len(raw.counts), profile)
    gradient = SceneChunks(device, 'pullback', chunk, len(raw.counts), profile)
    for i, draw in enumerate(draws):
        eps = tx.draw(attr, draw).received-z
        received = transform(sent+eps, raw.tiers, raw.counts, bank, float(rx.power)*.5, chunk)
        packet = replace(raw, received=received)
        with decode.measure() as decode_chunk:
            points = decoded_scene(attr, packet, rx, decode_chunk)
        probes = pixel_probes(points, views, scene, count, rng)
        del points
        panel = slice(i*count, (i+1)*count)
        with gradient.measure() as grad_chunk:
            for bi, batch in enumerate(receiver_batches(packet, rx, grad_chunk, rx.unit)):
                rows, _, live, sample, gains, q, xyz = batch
                # 对全档解码和整幅渲染求导，邻居对本段的读取同样参与回传。
                g = pullback(attr, sample, gains, q, xyz, live, rx, geom, probes[:, rows])
                active = raw.tiers[rows] >= stage
                g = g[active]
                part = slice(offsets[bi*grad_chunk], offsets[min((bi+1)*grad_chunk, len(offsets)-1)])
                current[part, panel] = g[:, :, sl].cpu()
                trace[part] += g.double().square().sum((1, 2)).cpu()
                if bank:
                    error = (received[rows, :sl.start]-z[rows, :sl.start])[active]
                    previous[part, panel] = g[:, :, :sl.start].bmm(error.unsqueeze(-1)).squeeze(-1).cpu()
                del g
        del probes, eps, received, packet
        print(scene.name, plan['layout'], 'probe', i+1, '/', len(draws),
              round(time.monotonic()-start, 1), 'sec', torch.cuda.max_memory_reserved()//2**20, 'MiB', flush=True)
    return current, previous, trace

@torch.no_grad()
def compile_response(code, live, current, previous, trace, *, need_basis, partial=False):
    """以当前段白噪声的预期响应为单位。只在归一化后压缩缓存，损失和前缀投影保持 float32。"""
    b, _, w = code.shape
    probes = current.size(1)
    ids = live.flatten().nonzero().flatten().cpu()
    if (len(ids) != len(current) or current.shape != (len(ids), probes, w)
            or trace.shape != (len(ids),) or not torch.isfinite(trace).all() or (trace < 0).any()
            or not torch.isfinite(previous).all() or not torch.isfinite(code).all()):
        raise ValueError('训练响应与本段实际行数不一致')
    factors = torch.zeros(b*BLOCK, probes, w, dtype=torch.float16)
    prefix = torch.zeros(b*BLOCK, probes)
    projector = torch.zeros(w, w, dtype=torch.float64)
    responsive = 0
    mass, quantized, error = 0., 0., 0.
    # f 已除以 sqrt(T)。乘 T^((1-alpha)/2) 后得到 J/T^(alpha/2)。
    # 同一场景和布局用同一常数稳定半精度存储，末尾的 scale 会抵消此常数。
    if partial:
        stabilizer = trace.double().pow(1-PARTIAL_ALPHA).mean().sqrt()
        if not stabilizer > 0:
            raise FloatingPointError('部分归一化需要有效的渲染响应')
    for rows, j, p, t in zip(ids.split(4096), current.split(4096), previous.split(4096),
                             trace.split(4096), strict=True):
        f, prior = normalized_response(j, p, t)
        # 仍用原先的逐点归一方向初始化公共基，避免更改特征分解和零响应点判断。
        gram = f.double().transpose(1, 2).bmm(f.double())
        if partial:
            weight = (t.double().pow((1-PARTIAL_ALPHA)/2)/stabilizer).float()
            f = f*weight[:, None, None]
            prior = prior*weight[:, None]
        compact = f.half()
        factors.index_copy_(0, rows, compact)
        prefix.index_copy_(0, rows, prior)
        mass += float(f.double().square().sum())
        quantized += float(compact.double().square().sum())
        error += float((f-compact.float()).double().square().sum())
        active = gram.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
        responsive += int(active.sum())
        if need_basis and active.any():
            u = torch.linalg.eigh(gram[active]).eigenvectors[:, :, -w//4:]
            projector += (u @ u.transpose(1, 2)).sum(0)
    if not (mass > 0 and quantized > 0 and error < 1.e-6*mass and prefix.isfinite().all()):
        raise FloatingPointError('无有效增量响应或存储精度不足')
    scale = (b/quantized)**.5
    group_prefix = prefix.reshape(b, BLOCK//LOCAL, LOCAL, probes).sum(2)*scale
    captured = dict(code=code.cpu(), live=live.cpu(), factors=factors.view(b, BLOCK, probes, w),
                    prefix=group_prefix, scale=scale, projector=projector/responsive if need_basis else None)
    stats = dict(blocks=b, active=len(ids), responsive=responsive, relative_roundoff=(error/mass)**.5,
                 mean_increment_share=mass/responsive, normalization=scale)
    if partial:
        captured['trace'] = trace
        stats.update(point_alpha=PARTIAL_ALPHA, storage_stabilizer=float(stabilizer))
    return captured, stats


def cache_dir(out, stage, scene, layout):
    return out/f'q{stage}'/'cache'/scene/layout


def existing_q2(folder, plan, code, live):
    """q1 未变时仅复用经校验的 q2 渲染探针。q3 需要在新 q2 上重新求导。"""
    entry = read(folder/'ready.json')
    path = folder/'response.pt'
    if (plan['stage'] != 2 or plan['version'] != COORDINATED or entry['plan'] != dict(plan, version=VERSION)
            or entry['sha256'] != digest(path)):
        raise ValueError('旧 q2 的前档、场景、信道或渲染探针不匹配')
    state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if (state.pop('plan') != entry['plan'] or not torch.equal(state['live'], live.cpu())
            or not torch.equal(state['code'], code.cpu())):
        raise ValueError('旧 q2 的布局或码字不匹配')
    plan['reused_q2'] = entry['sha256']
    return state, entry['stats']


def replay_fields(tx, rx, sent):
    """发送张量保留已经保护的前档与本段原码字。坐标和块增益只缓存实际接收结果。"""
    raw = tx.clean
    fields = dict(sent=sent, tiers=raw.tiers, counts=torch.as_tensor(raw.counts),
                  unit=rx.unit, gains=rx.gains, frame=rx.frame, power=torch.as_tensor(rx.power))
    if (sent.shape != raw.received.shape or sent.size(0) != len(raw.tiers)
            or sum(raw.counts) != len(raw.tiers) or len(rx.unit) != len(raw.tiers)
            or len(rx.gains) != len(raw.counts)):
        raise ValueError('配对渲染的波形、坐标或块增益行数不一致')
    return {key: v.detach().cpu().contiguous() for key, v in fields.items()}


@torch.no_grad()
def prepare(args):
    if args.reuse_q2 and args.partial_normalization:
        raise ValueError('旧 q2 缓存缺少原始逐点幅度，需要重新计算渲染探针')
    folder = cache_dir(args.out, args.stage, args.scene, args.layout)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'response.pt'
    if (folder/'ready.json').exists():
        raise ValueError('该场景的响应已保存')
    geo, attr, scene, config, specs, bank, plan = freeze(args, True)
    tx, rx, segment = delivery(args, geo, attr, scene, config, specs, plan)
    pilot = calibration(scene, specs)
    draws = pilot['pilot_draws']
    draws = draws+[s+4*8192 for s in draws]
    agenda = pilot['pilot_views']
    if (set(draws).intersection(plan['draws']) or not set(agenda).issubset(scene.record['train_view_names'])
            or set(agenda).intersection(scene.record['test_view_names'])):
        raise ValueError('训练和评估必须独立')
    plan.update(training_views=agenda, training_draws=draws, projection_seed=pilot['selection_seed']+1,
                probes=8, chunk=args.chunk)
    print(args.scene, args.layout, 'q', args.stage, 'points', len(segment.rows),
          'uses', plan['uses'], 'per segment', plan['segments'], flush=True)
    code, live = dense_segment(tx.clean.received, segment, args.stage)
    if args.reuse_q2:
        old = cache_dir(args.reuse_q2, args.stage, args.scene, args.layout)
        payload, stats = existing_q2(old, plan, code, live)
    else:
        panels = training_probes(attr, tx, rx, scene, bank, segment, plan, args.chunk,
                                 profile=getattr(args, 'profile_chunks', False))
        payload, stats = compile_response(code, live, *panels, need_basis=args.layout == 'uniform',
                                          partial=args.partial_normalization)
        del panels
    if args.coordinated:
        raw = tx.clean
        sent = transform(raw.received, raw.tiers, raw.counts, bank, None, args.chunk)
        payload['wire_mean'] = prefix_cue(sent, segment, args.stage, live).cpu()
        if plan.get('anchored'):
            payload['replay'] = replay_fields(tx, rx, sent)
        del payload['prefix']  # 训练缓存不保留前档误差。
    write(folder/'plan.json', plan)
    save(path, dict(plan=plan, **payload))
    write(folder/'ready.json', dict(plan=plan, stats=stats, sha256=digest(path)))
    print('saved', stats, flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--reuse-q2', type=Path)
    parser.add_argument('--layout', choices=MODES, required=True)
    with stable_rasterization(512*2**20):
        prepare(parser.parse_args())
