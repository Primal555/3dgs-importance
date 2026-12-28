"""用 G2 独立训练视角同时测量各段的能量与渲染响应，以及四个终点对 q1 的梯度。"""
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
import time

import torch

from .codeword_sensitivity import pullback
from .data import Geometry
from .execution_chunks import profile_chunks
from .independent_direction import LOCAL, pad_blocks
from .online_geometry_scene import BLOCK, _decode_batches, decoded_scene, receiver_batches
from .online_geometry_training import render, write
from .power_cross import VERSION, centered_gram, moments, q1_gradient, vector
from .progressive_power import TRAIN, section, transform
from .progressive_power_cache import arguments, delivery, freeze
from .spatial_protection import calibration
from .stable_raster import stable_rasterization
from .value_experiment import save


def options(*, allow_capacity=False):
    parser = arguments()
    if allow_capacity:
        parser.add_argument('--capacity', action='store_true', help='仅改变增强段的选向约束')
    parser.add_argument('--layout', choices=('uniform', 'mixed', 'b80'), required=True)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    args.coordinated = args.partial_normalization = args.stage > 1
    if args.anchored or (args.layout != 'uniform' and args.stage != 3):
        raise ValueError('两项检查都从半归一化的 G2 出发，混档需要三段齐备')
    return args


@torch.enable_grad()
def render_probes(points, views, scene, count, rng):
    """每个视角只渲染一次。最后一列单独保存负源图 PSNR 的真实梯度。"""
    leaf = points.detach().requires_grad_()
    probes = points.new_zeros(count+1, *points.shape)
    losses = []
    for camera, source in views:
        rgb = render(leaf, camera, scene.degree, scene.record['white_background'])
        factor = 1/math.sqrt(rgb.numel()*len(views))
        for i in range(count):
            signs = torch.empty_like(rgb).bernoulli_(.5, generator=rng).mul_(2).sub_(1)
            g, = torch.autograd.grad(rgb, leaf, signs.mul_(factor), retain_graph=True)
            probes[i].add_(g)
        loss = 10*(rgb-source).square().mean().clamp_min(1.e-15).log10()
        g, = torch.autograd.grad(loss, leaf)
        probes[-1].add_(g, alpha=1/len(views))
        losses.append(loss.detach())
        del g, rgb, loss
    return probes, -float(torch.stack(losses).mean())


def tuned(name, packet, first, run):
    """实际收包上测试吞吐。测速不累积梯度或触发新噪声。"""
    size = profile_chunks(packet.received.device, name, run, first=first,
                          total=len(packet.counts), full_batch=False, repeats=2)
    torch.cuda.empty_cache()
    return size


def compare_slice(first, second, n):
    torch.testing.assert_close(first[:n], second[:n], rtol=2.e-4, atol=3.e-5)


@torch.no_grad()
def measure(args):
    if args.scene not in TRAIN or args.layout == 'b80':
        raise ValueError('校准禁用留出场景和 B80')
    endpoint = 'mixed' if args.layout == 'mixed' else f'q{args.stage}'
    folder = args.results/'probe'/args.scene/endpoint
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    geo, attr, scene, config, specs, bank, plan = freeze(args, False)
    pilot = calibration(scene, specs)
    train, draws = pilot['pilot_views'], pilot['pilot_draws']
    seed = specs[0].draw+20000000
    if (not set(train).issubset(scene.record['train_view_names']) or set(train) & set(plan['views'])
            or set(draws+[seed]) & set(plan['draws'])):
        raise ValueError('训练视角、收包和验证必须独立')
    tx, rx, _ = delivery(args, geo, attr, scene, config, [replace(specs[0], draw=seed)], plan)
    raw = tx.clean
    z = raw.received
    n = len(raw.counts)
    device = z.device
    var = float(rx.power)*.5
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    plan.update(check=VERSION, training_views=train, training_draws=draws, projection_seed=pilot['selection_seed'],
                probes=4, endpoint=endpoint, q1_ids=sha256(tx.ids.cpu().numpy().tobytes()).hexdigest(),
                q1_hash=sha256(z[:, :16].contiguous().cpu().numpy().tobytes()).hexdigest())
    write(folder/'plan.json', plan)
    print('probe', args.scene, endpoint, 'rows', len(z), 'blocks', n, 'uses', plan['uses'], flush=True)
    lookup, refs = scene.views(selected=train)
    views = [(lookup[k], refs.get(lookup[k], device)) for k in train]
    gen = torch.Generator(device=device).manual_seed(plan['projection_seed'])
    sl = section(args.stage)
    width = sl.stop-sl.start
    sums = torch.zeros(2, width, width, device=device, dtype=torch.float64)
    gram = z.new_zeros(n, BLOCK//LOCAL, 16, 16)
    chosen = torch.empty(*gram.shape[:-1], 4)
    gradient = []
    stats = []
    bank[0].requires_grad_(True)
    origin = vector(bank[0]).cpu()
    sent = transform(z, raw.tiers, raw.counts, bank, None, n)
    clean_q1, live = pad_blocks(z[:, :16], raw.counts)
    selected = bank[0].transfer(clean_q1, live)[1]
    chosen.copy_(selected)
    del selected, clean_q1, live
    sizes = {}
    for trial, draw in enumerate(draws):
        eps = tx.draw(attr, draw).received-z
        received = transform(sent+eps, raw.tiers, raw.counts, bank, var, n)
        packet = replace(raw, received=received)
        if not trial:
            def decode(size):
                return next(_decode_batches(attr, packet, rx, size, rx.unit))[-1]

            sizes['decode'] = tuned('decode', packet, args.chunk, decode)
            ref = decode(min(args.chunk, sizes['decode']))
            compare_slice(ref, decode(sizes['decode']), len(ref))
            del ref
        points = decoded_scene(attr, packet, rx, sizes['decode'])
        probes, psnr = render_probes(points, views, scene, plan['probes'], gen)
        del points
        dtheta = torch.zeros_like(origin, device=device, dtype=torch.float64)
        by_tier = z.new_zeros(3, dtype=torch.float64)

        def backward(batch):
            rows, _, mask, sample, gains, q, xyz = batch
            return pullback(attr, sample, gains, q, xyz, mask, rx, geom, probes[:, rows])

        if not trial:
            def test(size):
                return backward(next(receiver_batches(packet, rx, size, rx.unit)))

            sizes['backward'] = tuned('pullback', packet, max(8, args.chunk//2), test)
            ref = test(min(max(8, args.chunk//2), sizes['backward']))
            compare_slice(ref, test(sizes['backward']), len(ref))
            del ref

        step = sizes['backward']
        peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for bi, batch in enumerate(receiver_batches(packet, rx, step, rx.unit)):
            rows, _, live, *_ = batch
            b = bi*step
            counts = raw.counts[b:b+len(live)]
            tiers = raw.tiers[rows]
            code = z[rows]
            g = backward(batch)
            if args.layout == 'uniform':
                ids = torch.arange(len(live), device=device)[:, None].expand_as(live)[live]
                c, s = moments(code[:, sl], g[:, :-1, sl], ids, len(live))
                sums[0].add_(c)
                sums[1].add_(s)
            # q1 方向仅作用于差分，组边界和实际 q1 收包相同。
            j = g[:, :-1, :16]
            gram[b:b+len(live)].add_(centered_gram(j, live))
            by_tier.index_add_(0, tiers.long()-1, j.square().sum((1, 2)).double())
            dg, tx_copy, rx_copy = q1_gradient(bank, code, tiers, counts, eps[rows], var, g[:, -1])
            if bi == 0:
                compare_slice(sent[rows], tx_copy, len(code))
                compare_slice(received[rows], rx_copy, len(code))
            dtheta.add_(dg)
            del g, j, dg, tx_copy, rx_copy
        if not (torch.isfinite(dtheta).all() and torch.isfinite(gram).all() and dtheta.norm() > 0):
            raise FloatingPointError('q1 参数梯度或子空间响应异常')
        gradient.append(dtheta.cpu())
        stats.append(dict(draw=draw, source=psnr, grad_norm=float(dtheta.norm()),
                          q1_trace_by_tier=by_tier.tolist(), chunks=sizes,
                          peak_mib=max(peak, torch.cuda.max_memory_allocated())//2**20,
                          seconds=time.monotonic()-start))
        write(folder/'progress.json', stats)
        print(scene.name, endpoint, trial+1, '/', len(draws), stats[-1], flush=True)
        del probes, packet, eps, received
    if args.layout == 'uniform':
        if not (sums[1].trace() > 0 and torch.isfinite(sums).all()):
            raise ValueError('无效的渲染响应')
        sums /= sums[1].trace().clone()
    payload = dict(plan=plan, stats=stats, moments=sums.cpu(), gram=gram.cpu(), chosen=chosen,
                   gradient=torch.stack(gradient), origin=origin,
                   names={k: v.numel() for k, v in bank[0].named_parameters()})
    save(folder/'probe.pt', payload)
    print('ready', folder, flush=True)


if __name__ == '__main__':
    args = options()
    with stable_rasterization(512*2**20):
        measure(args)
