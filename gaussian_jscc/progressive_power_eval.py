"""用同一 G2 场景、坐标收包和四次属性噪声，分离前缀与新增段的画质贡献。"""
from dataclasses import replace
from itertools import combinations
import time

import torch

from .anchored_direction import AnchoredDirection
from .coordinated_direction import CoordinatedDirection, similarity
from .direction_distill_replay import packet_digest, real_views
from .execution_chunks import profile_chunks
from .online_geometry_scene import _decode_batches, decoded_scene
from .online_geometry_training import load, write
from .progressive_power import transform
from .progressive_power_cache import arguments, delivery, freeze
from .spatial_protection import render_errors
from .stable_raster import stable_rasterization


TARGETS = ('source', 'photo')


def scores(errors):
    """每个视角、每次噪声先各自转为 PSNR，再对视角和试次平均。"""
    if errors.ndim != 3 or errors.shape[2] != 2 or not torch.isfinite(errors).all() or (errors < 0).any():
        raise ValueError('渲染误差维度或数值错误')
    db = -10*errors.double().clamp_min(1.e-15).log10()
    return dict(mean=dict(zip(TARGETS, db.mean((0, 1)).tolist())),
                draws=[dict(zip(TARGETS, r)) for r in db.mean(0).tolist()], mse=errors.tolist())


def difference(a, b):
    return {k: a['mean'][k]-b['mean'][k] for k in TARGETS}


def variants(bank, before=None):
    # 所有比较都复用同一份末步权重，prefix 仅关闭当前增量段。
    yield 'base', [], None
    if len(bank) > 1:
        yield 'prefix', bank[:-1], None
    if isinstance(bank[-1], CoordinatedDirection):
        if len(bank) == 3:
            yield 'q1_only', bank[:1], None
        if isinstance(bank[-1], AnchoredDirection):
            final = bank[-1]
            if before is None or not torch.equal(before.basis, final.basis):
                raise ValueError('校正前后必须使用同一份公共基')
            public = AnchoredDirection(final.stage, final.basis.cpu(), public=True)
            yield 'public', bank[:-1]+[public.to(final.basis.device).eval()], None
            yield 'before_render', bank[:-1]+[before], None
    else:
        yield 'fixed145', bank, 1.45
    yield 'protected', bank, None


def direction_summary(frames):
    """在同一增量段中，按真实交付顺序比较四次独立接收。单点小组没有差异分量。"""
    tx, *rx = frames
    if not len(tx):
        return dict(groups=0)
    full = tx.size(-2) == 4*tx.size(-1)
    rank = tx.size(-1) if full else tx.size(1)

    def mean_map(x):
        if full:
            return torch.einsum('nir,njr->ij', x, x)/len(x)
        return torch.einsum('nri,nrj->rij', x, x)/len(x)

    def overlaps(pairs):
        if full:
            return float(torch.stack([(a.mT @ b).square().sum((-1, -2)).mean()/rank for a, b in pairs]).mean())
        return float(torch.stack([similarity(a, b).mean() for a, b in pairs]).mean())

    aligned = overlaps((tx, r) for r in rx)
    repeat = overlaps(combinations(rx, 2))
    result = dict(groups=len(tx), direction_overlap=aligned, receiver_repeat=repeat)
    if len(tx) > 1:
        product = mean_map(tx)*torch.stack([mean_map(r) for r in rx]).mean(0)
        unmatched = (float(product.sum()/rank)*len(tx)-aligned)/(len(tx)-1)
        result.update(cross_group=unmatched, paired_advantage=aligned-unmatched)
    return result


@torch.no_grad()
def evaluate(args):
    folder = args.out/f'q{args.stage}'/'eval'/args.scene/args.layout
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'complete.json').exists():
        raise ValueError('该场景已通过评估')
    start = time.monotonic()
    geo, attr, scene, config, specs, bank, plan = freeze(args, False)
    tx, rx, _ = delivery(args, geo, attr, scene, config, specs, plan)
    z = tx.clean.received
    # DrJohnson 全 q3 的四次噪声合计超过 5 GB。逐次生成，按场景大小决定是否常驻 GPU。
    store = 'cpu' if z.numel()*z.element_size()*len(specs) > 2**30 else z.device
    noise = [tx.draw(attr, seed).received.sub_(z).to(store) for seed in plan['draws']]
    plan.update(packet_digests=[packet_digest(z, eps, rx) for eps in noise], chunk=args.chunk,
                comparison='同一坐标和增益收包。finite 仅关闭属性噪声。每个条件使用同一档位表和各段总能量。')
    decode_chunk = None if getattr(args, 'profile_chunks', False) else args.chunk
    write(folder/'plan.json', plan)
    views = real_views(scene, plan['views'], args.device)

    def errors(observed, channel):
        nonlocal decode_chunk
        packet = replace(tx.clean, received=observed)
        if decode_chunk is None:
            # 评估的所有配对条件共用同一分片。在发送、接收张量都驻留时测量首批。
            def decode(size):
                next(_decode_batches(attr, packet, channel, size, channel.unit))

            decode_chunk = profile_chunks(z.device, 'decode', decode, first=args.chunk,
                                          total=len(packet.counts), full_batch=False, repeats=1)
            plan['decode_chunk'] = decode_chunk
            write(folder/'plan.json', plan)
        points = decoded_scene(attr, packet, channel, decode_chunk)
        rows = []
        # 逐组搬运相机和目标图。留出场景使用完整测试集，显存无须随视角数增长。
        for j in range(0, len(views), 8):
            part = [(cam, src.to(z.device), photo.to(z.device)) for cam, src, photo in views[j:j+8]]
            rows.append(render_errors([points], scene, part))
        return torch.cat(rows)

    awgn, finite, alignment = {}, {}, {}
    before = None
    if isinstance(bank[-1], AnchoredDirection):
        directory = args.out/f'q{args.stage}'/'train'
        snapshot = load(directory/'before_render.pt')
        if (snapshot['plan'] != load(directory/'final.pt')['plan']
                or snapshot['step'] != snapshot['plan']['response_steps']):
            raise ValueError('渲染校正前的权重身份不符')
        before = AnchoredDirection(args.stage)
        before.load_state_dict(snapshot['model'])
        before.to(z.device).eval().requires_grad_(False)
    for key, layers, fixed in variants(bank, before):
        track = key == 'protected' and isinstance(layers[-1], CoordinatedDirection)
        frames = []

        def link(x, var):
            if not layers:
                return x
            audit = [] if track and var != 0. else None
            chunk = max(args.chunk, decode_chunk or 0) if before is not None else args.chunk
            result = transform(x, tx.clean.tiers, tx.clean.counts, layers, var, chunk, fixed=fixed,
                               directions=audit)
            if audit is not None:
                frames.append(torch.cat(audit))
            return result

        sent = link(z, None)
        if key in ('base', 'protected'):
            clean = link(sent, 0.)
            finite[key] = scores(errors(clean, replace(rx, power=0.)))
            finite[key]['inverse_max_abs'] = float((clean-z).abs().max())
            del clean
        rows = []
        for eps in noise:
            recovered = link(sent+eps.to(z.device), float(rx.power)*.5)
            rows.append(errors(recovered, rx))
            del recovered
        awgn[key] = scores(torch.cat(rows, 1))
        if track:
            alignment = direction_summary(frames)
        print(scene.name, args.layout, args.stage, key, awgn[key]['mean'],
              round(time.monotonic()-start, 1), 'sec', flush=True)
        del sent
    full = awgn['protected']
    delta = dict(awgn=difference(full, awgn['base']),
                 increment=difference(full, awgn.get('prefix', awgn['base'])),
                 finite=difference(finite['protected'], finite['base']))
    if 'fixed145' in awgn:
        delta['dynamic_vs_fixed145'] = difference(full, awgn['fixed145'])
    if 'q1_only' in awgn:
        delta['q2_on_q3'] = difference(awgn['prefix'], awgn['q1_only'])
    if before is not None:
        delta['public_vs_prefix'] = difference(awgn['public'], awgn['prefix'])
        delta['local_vs_public'] = difference(awgn['before_render'], awgn['public'])
        delta['render_vs_local'] = difference(full, awgn['before_render'])
        delta['final_vs_public'] = difference(full, awgn['public'])
    write(folder/'complete.json', dict(plan=plan, awgn=awgn, finite=finite, delta=delta,
                                       alignment=alignment,
                                       seconds=time.monotonic()-start,
                                       peak_mib=torch.cuda.max_memory_reserved()//2**20))
    print('complete', delta, flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--layout', choices=('uniform', 'b80'), required=True)
    with stable_rasterization(512*2**20):
        evaluate(parser.parse_args())
