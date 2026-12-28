"""冻结 G2，分别收集三个整档终点对整段前缀的渲染导数。"""
from dataclasses import replace
from hashlib import sha256
import time

import torch

from .codeword_sensitivity import pixel_probes, pullback
from .context_wire_experiment import receive
from .data import Geometry
from .direction_distill_replay import packet_digest
from .execution_chunks import profile_chunks
from .independent_direction import LOCAL, pad_blocks
from .online_geometry_scene import BLOCK, _decode_batches, decoded_scene, receiver_batches
from .online_geometry_training import digest, load, read, write
from .power_cross_probe import compare_slice, options
from .progressive_power import TRAIN, section, transform
from .progressive_power_cache import delivery, freeze
from .spatial_protection import calibration
from .stable_raster import stable_rasterization
from .value_experiment import save


VERSION = 'g2_axes_v1'
PROBES = 4


def fingerprint(tensor):
    return sha256(tensor.detach().contiguous().cpu().numpy()).hexdigest()


def pin_packet(path, rx):
    """坐标树的 GPU 浮点归约会有尾数差异，跨进程直接重用第一次的接收结果。"""
    stored = {k: getattr(rx, k).detach().cpu() for k in ('unit', 'frame', 'gains')}
    save(path, dict(**stored, power=float(rx.power)))
    return digest(path)


def replay_packet(path, rx, checksum):
    if digest(path) != checksum:
        raise ValueError('坐标收包摘要校验失败')
    stored = load(path)
    if stored['power'] != float(rx.power):
        raise ValueError('收包噪声估计不一致')
    data = {}
    for key in ('unit', 'frame', 'gains'):
        x = getattr(rx, key)
        val = stored[key].to(x.device)
        torch.testing.assert_close(x, val, atol=1e-6 if key == 'unit' else 0., rtol=0.)
        data[key] = val
    return replace(rx, **data)


def group_response(g, live, common):
    """16 点内先分离均值。差异的整宽 Gram 保留同一探针下各段的交叉项。"""
    padded = g.new_zeros(*live.shape, *g.shape[1:])
    padded[live] = g
    x = padded.unflatten(1, (-1, LOCAL))
    mask = live.unflatten(1, (-1, LOCAL))[..., None, None]
    size = mask.sum(2).clamp_min(1)
    mu = x.sum(2)/size
    centered = ((x-mu.unsqueeze(2))*mask).flatten(2, 3)
    gram = centered.mT @ centered
    stats = []
    for i, basis in enumerate(common, 1):
        m = mu[..., section(i)]
        stats.append(torch.stack([m.square().sum((-1, -2)),
                                  (m @ basis).square().sum((-1, -2))], -1)*size.squeeze(-1))
    return gram, torch.stack(stats, -2)


def projected_parts(g, error, stages):
    """对测试噪声 A 的雅可比投影另一份噪声 B 的恢复残差。"""
    return torch.stack([(g[:, :, section(i)]*error[:, None, section(i)]).sum(-1)
                        for i in range(1, stages+1)], -1)


def settings(args):
    if args.scene not in TRAIN or args.layout != 'uniform':
        raise ValueError('跨段检查只使用有独立校准视角的整档场景')
    args.coordinated = args.partial_normalization = args.stage > 1
    return freeze(args, False)


@torch.no_grad()
def collect(args):
    start = time.monotonic()
    folder = args.results/'probe'/args.scene/f'q{args.stage}'
    folder.mkdir(parents=True, exist_ok=True)
    geo, attr, scene, config, specs, bank, plan = settings(args)
    pilot = calibration(scene, specs)
    tx, rx, _ = delivery(args, geo, attr, scene, config, specs, plan)
    raw = tx.clean
    z = raw.received
    stage = args.stage
    device = z.device
    n, w = len(raw.counts), z.size(-1)
    seed = specs[0].draw+20000000
    previous = read(folder/'complete.json') if (folder/'complete.json').exists() else None
    fit_rx = None
    if previous is None:
        _, fit_rx = receive(geo, attr, scene, tx, seed, plan['fields'])
        del _
    del geo
    if (set(pilot['pilot_views']) & set(plan['views']) or set(pilot['pilot_draws']) & set(plan['draws'])
            or not torch.all(raw.tiers == stage) or seed in plan['draws']):
        raise ValueError('探针与回放未分离或布局有误')
    plan.update(check=VERSION, training_views=pilot['pilot_views'], training_draws=pilot['pilot_draws'],
                fit_geometry=seed, probes=PROBES, ids=fingerprint(tx.ids), blocks=n,
                hashes=[fingerprint(z[:, section(k)]) for k in range(1, stage+1)],
                plan_scope='整档。每组均值和差异分离，导数在保护逆变换后、属性接收器前计算。')
    print(scene.name, stage, n, 'blocks', len(z), 'points', plan['uses'], 'uses', flush=True)
    common = [m.basis[:, :m.rank] for m in bank]
    sizes = {}
    profiles = {}

    def choose(key, first, fn):
        size = profile_chunks(device, key, fn, first=min(first, n), total=n, full_batch=False, repeats=2)
        ref = fn(min(first, size))
        compare_slice(ref, fn(size), len(ref))
        sizes[key] = size

    def send(size):
        counts = raw.counts[:size]
        rows = slice(0, int(sum(counts)))
        return transform(z[rows], raw.tiers[rows], counts, bank, None, size)

    choose('send', args.chunk, send)
    sent = transform(z, raw.tiers, raw.counts, bank, None, sizes['send'])
    plan.update(sent_hashes=[fingerprint(sent[:, section(k)]) for k in range(1, stage+1)])
    if previous is None:
        save(folder/'clean.pt', dict(code=z.cpu(), counts=torch.as_tensor(raw.counts), common=common[-1].cpu()))
    else:
        # 旧采样只有摘要。保留校准响应，重新生成并固化独立验证收包及其响应。
        keys = ('ids', 'hashes', 'geometry_draw', 'fit_geometry', 'stage', 'prefix', 'base',
                'tier_hash', 'training_views', 'training_draws', 'views', 'draws', 'probes', 'check')
        if any(plan[k] != previous[k] for k in keys):
            raise ValueError('不能复用不匹配的校准响应')
        profiles['fit'] = previous['times']['fit']
        sizes.update(previous['chunks'])
        plan['fit_reused'] = True
        plan['previous_test_packets'] = previous['test_packets']
    plan['packet_file'] = pin_packet(folder/'packet.pt', rx)
    sets = [('fit', pilot['pilot_views'], pilot['pilot_draws'], fit_rx, pilot['selection_seed']),
            ('test', plan['views'], plan['draws'][:2], rx, pilot['selection_seed']+123456)]
    for key, names, draws, rec, select in sets:
        if rec is None:
            continue
        cameras, _ = scene.views(selected=names)
        views = [cameras[name] for name in names]
        rng = torch.Generator(device=device).manual_seed(select)
        geom = Geometry(rec.frame[:3], rec.frame[3:], 16)
        gram = torch.zeros(n, BLOCK//LOCAL, w, w)
        mean = torch.zeros(n, BLOCK//LOCAL, stage, 2)
        cross = torch.zeros(stage, stage, device=device, dtype=torch.float64)
        cross_block = torch.zeros_like(cross)
        profile = []
        test_noise = []
        for i, draw in enumerate(draws):
            moment = time.monotonic()
            torch.cuda.reset_peak_memory_stats(device)
            eps = tx.draw(attr, draw).received.sub_(z)
            if key == 'test':
                test_noise.append(packet_digest(z, eps, rec))
            if 'receive' not in sizes:
                def run(size):
                    counts = raw.counts[:size]
                    rows = slice(0, int(sum(counts)))
                    return transform(sent[rows]+eps[rows], raw.tiers[rows], counts,
                                     bank, float(rec.power)*.5, size)
                choose('receive', args.chunk, run)
            recovered = transform(sent+eps, raw.tiers, raw.counts, bank, float(rec.power)*.5, sizes['receive'])
            del eps
            packet = replace(raw, received=recovered)
            if 'decode' not in sizes:
                choose('decode', args.chunk, lambda c: next(_decode_batches(attr, packet, rec, c, rec.unit))[-1])
            points = decoded_scene(attr, packet, rec, sizes['decode'])
            probes = pixel_probes(points, views, scene, PROBES, rng)
            del points

            def back(batch):
                rows, _, live, sample, gains, q, xyz = batch
                return pullback(attr, sample, gains, q, xyz, live, rec, geom, probes[:, rows])

            if 'back' not in sizes:
                choose('back', max(1, args.chunk//2),
                       lambda c: back(next(receiver_batches(packet, rec, c, rec.unit))))
                print('chunks', sizes, flush=True)
            error = None
            if key == 'test' and stage == 3:
                other = tx.draw(attr, draws[1-i]).received.sub_(z)
                error = transform(sent+other, raw.tiers, raw.counts, bank, float(rec.power)*.5,
                                  sizes['receive']).sub_(z)
                del other
            combined = cross.new_zeros(PROBES, stage)
            for b, batch in enumerate(receiver_batches(packet, rec, sizes['back'], rec.unit)):
                rows, _, live, *_ = batch
                g = back(batch)
                full, dc = group_response(g, live, common)
                offset = b*sizes['back']
                sl = slice(offset, offset+len(live))
                gram[sl].add_(full.cpu())
                mean[sl].add_(dc.cpu())
                if error is not None:
                    parts = projected_parts(g, error[rows], stage)
                    padded = parts.new_zeros(*live.shape, PROBES, stage)
                    padded[live] = parts
                    by_block = padded.sum(1, dtype=torch.float64)
                    combined += by_block.sum(0)
                    vec = by_block.flatten(0, 1)
                    cross_block.addmm_(vec.T, vec)
                    del padded, parts
                del g, full, dc
            cross.addmm_(combined.T, combined)
            del packet, recovered, probes, error
            torch.cuda.synchronize(device)
            profile.append(dict(draw=draw, seconds=time.monotonic()-moment,
                                peak_mib=torch.cuda.max_memory_allocated(device)//2**20))
            print(key, profile[-1], flush=True)
        profiles[key] = profile
        save(folder/(key+'.pt'), dict(gram=gram.div_(len(draws)*PROBES), mean=mean.div_(len(draws)*PROBES),
                                     cross=cross.cpu(), cross_block=cross_block.cpu()))
        if key == 'test':
            plan.update(test_packets=test_noise)
        del gram, mean, views, cameras
    plan.update(chunks=sizes, times=profiles, seconds=time.monotonic()-start)
    write(folder/'complete.json', plan)
    print('probe done', plan['seconds'], flush=True)


if __name__ == '__main__':
    with stable_rasterization(512*2**20):
        collect(options())
