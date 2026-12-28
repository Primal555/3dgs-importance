"""同一份 G2 收包上只切换末段差异能量的分配方法，接收器独立推断方向和倍率。"""
from dataclasses import replace
from pathlib import Path
import time

import torch

from .direction_distill_replay import packet_digest, real_views
from .enhancement_energy import MODES, map_section
from .independent_direction import pad_blocks
from .online_geometry_scene import _decode_batches, decoded_scene
from .online_geometry_training import read, write
from .progressive_power import dense_segment, prefix_cue, section, transform
from .progressive_power_cache import arguments, delivery, freeze
from .progressive_power_eval import difference, scores
from .spatial_protection import render_errors
from .stable_raster import stable_rasterization


def apply_blocks(model, code, live, cue, variance, fraction, chunk):
    results, logs = [], []
    for x, mask, prefix in zip(code.split(chunk), live.split(chunk), cue.split(chunk), strict=True):
        y, stats = map_section(model, x, mask, prefix, variance, fraction)
        results.append(y[mask])
        logs.append(stats)
    return torch.cat(results), {k: torch.cat([s[k] for s in logs]) for k in logs[0]}


class PairedPackets:
    """发送端和接收端各自只运行一次前缀。不同方法共享档位、坐标、前缀波形和属性噪声。"""

    def __init__(self, packet, segment, bank, chunk):
        self.packet, self.segment, self.bank, self.chunk = packet, segment, bank, chunk
        self.stage = len(bank)
        self.sl = section(self.stage)
        z = packet.received
        self.wire = transform(z, packet.tiers, packet.counts, bank[:-1], None, chunk)
        code, self.live = dense_segment(z, segment, self.stage)
        cue = prefix_cue(self.wire, segment, self.stage, self.live)
        self.tails, self.tx, self.summary = {}, {}, {}
        for name, f in MODES.items():
            tail, stats = apply_blocks(bank[-1], code, self.live, cue, None, f, chunk)
            self.tails[name], self.tx[name] = tail, stats
            drift = float(stats['drift'].max())
            if not drift < 3.e-6:
                raise FloatingPointError(f'{name} 每块能量或差异份额不符，最大偏差 {drift}')
            self.summary[name] = dict(
                peak_energy_or_quota_error=drift, mean_ratio=float(stats['ratio'].mean()),
                moved_pct=float(100*stats['moved'].double().sum()/stats['energy'].double().sum()))

    def recover(self, noise, variance):
        # 只将实际收到的前档波形用于选方向。末段按原物理块重新补齐，空段无收发。
        seg, raw = self.segment, self.packet
        observation = self.wire if noise is None else self.wire+noise
        cue = prefix_cue(observation, seg, self.stage, self.live)
        prefix = transform(observation, raw.tiers, raw.counts, self.bank[:-1], variance, self.chunk)
        del observation
        if noise is not None:
            yield 'prefix', prefix, {}
        eps = 0. if noise is None else noise[seg.rows, self.sl]
        for name, fraction in MODES.items():
            observation, live = pad_blocks(self.tails[name]+eps, seg.counts[seg.counts > 0])
            restored, stats = apply_blocks(self.bank[-1], observation, live, cue, variance,
                                           fraction, self.chunk)
            # 先完成独立解码，再使用发送统计量记录误差。每次渲染完马上复用输出缓冲区。
            sent = self.tx[name]
            audit = dict(ratio_mae=float((stats['ratio']-sent['ratio']).abs().mean()),
                         scale_rmse=float((stats['scale']/sent['scale']-1).square().mean().sqrt()))
            prefix[seg.rows, self.sl] = restored
            del observation, restored
            yield name, prefix, audit


def tune_decoder(attr, packet, rx, maximum):
    """实测同一场景解码吞吐。扣掉已驻留的码流、完整输出及渲染工作区后确定最大候选。"""
    device = packet.received.device
    maximum = min(len(packet.counts), maximum)
    first = min(64 if packet.received.size(1) == 96 else 96, maximum)
    history = []

    def one(size):
        it = _decode_batches(attr, packet, rx, size, rx.unit)
        next(it)

    def trial(size):
        one(size)
        torch.cuda.synchronize(device)
        initial = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(3):
            one(size)
        torch.cuda.synchronize(device)
        speed = 3*size/(time.perf_counter()-start)
        workspace = torch.cuda.max_memory_allocated(device)-initial
        history.append(dict(blocks=size, blocks_per_second=speed, workspace_mib=workspace/2**20))
        return max(workspace, 1)

    workspace = trial(first)
    free = torch.cuda.mem_get_info(device)[0]+torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device)
    # 多留一份全场噪声及逆变换缓冲，特别是有数百万个高斯的留出场景。
    room = free-2**30-4*packet.received.numel()*packet.received.element_size()
    limit = min(maximum, int(.90*max(room, 0)*first/workspace)//32*32)
    for size in sorted({min(limit, 320), limit//64*32, limit}):
        if size <= first:
            continue
        try:
            trial(size)
        except torch.cuda.OutOfMemoryError:
            break
    torch.cuda.empty_cache()
    best = max(v['blocks_per_second'] for v in history)
    # 在吞吐差距很小的候选中，选较大批量减少全场分批次数。
    return max(v['blocks'] for v in history if v['blocks_per_second'] >= .97*best), history


@torch.no_grad()
def evaluate(args):
    if args.decode_limit < 1:
        raise ValueError('解码批量上限必须为正')
    if args.device != 'cuda' or not args.coordinated or args.stage not in (2, 3):
        raise ValueError('需要 CUDA 及方向协调组的 q2 或 q3')
    key = Path(f'q{args.stage}')/'eval'/args.scene/args.layout
    folder = args.results/key
    if folder.resolve() == (args.out/key).resolve() or (folder/'complete.json').exists():
        raise ValueError('输出目录已存在或指向原实验')
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    original = read(args.out/key/'complete.json')
    geo, attr, scene, config, specs, bank, plan = freeze(args, False)
    tx, rx, segment = delivery(args, geo, attr, scene, config, specs, plan)
    for k in ('stage', 'prefix', 'base', 'checkpoint_step', 'ply', 'split', 'geometry',
              'scene', 'views', 'draws', 'tier_hash', 'segments', 'uses', 'snr_db', 'geometry_draw'):
        if plan[k] != original['plan'][k]:
            raise ValueError(f'与既有实验不符，字段 {k}')
    z = tx.clean.received
    pairs = PairedPackets(tx.clean, segment, bank, args.chunk)
    views = real_views(scene, plan['views'], args.device)
    # 一个场景的源图和照片只搬运一次，各组共用。相机顺序保持不变。
    views = [(cam, src.to(z.device), photo.to(z.device)) for cam, src, photo in views]
    batch, history = tune_decoder(attr, tx.clean, rx, args.decode_limit)
    plan.update(power=pairs.summary, decode_profile=history, decode_batch=batch,
                transfer='每块末段原能量的 5% 或 12% 转入所选差异，均值相对普通分量固定 4/3',
                packet_digests=[], finite_condition='仅关闭属性噪声，坐标及增益收包保持不变')
    print('decode', batch, history, 'power', pairs.summary, flush=True)
    write(folder/'plan.json', plan)

    def errors(observed, channel):
        nonlocal batch
        while True:
            try:
                points = decoded_scene(attr, replace(tx.clean, received=observed), channel, batch)
                break
            except torch.cuda.OutOfMemoryError:
                if batch <= 64:
                    raise
                batch //= 2
                plan['decode_batch'] = batch
                print('decode retry', batch, flush=True)
            torch.cuda.empty_cache()
        return render_errors([points], scene, views)

    finite_rx = replace(rx, power=0.)
    finite = {'base': scores(errors(z, finite_rx))}
    for name, recovered, _ in pairs.recover(None, 0.):
        drift = float((recovered-z).abs().max())
        if not drift < 1.e-4:
            raise FloatingPointError(f'{name} 无噪声逆变换偏差 {drift}')
        finite[name] = scores(errors(recovered, finite_rx))
        finite[name]['inverse_max_abs'] = drift
    del recovered
    audit = {k: [] for k in MODES}
    draws = {'prefix': [], **{k: [] for k in MODES}}
    for seed in plan['draws']:
        eps = tx.draw(attr, seed).received.sub_(z)
        plan['packet_digests'].append(packet_digest(z, eps, rx))
        for name, recovered, stat in pairs.recover(eps, float(rx.power)*.5):
            draws[name].append(errors(recovered, rx))
            if stat:
                audit[name].append(stat)
        del recovered, eps
        noisy = {k: scores(torch.cat(v, 1)) for k, v in draws.items()}
        delta = {k: dict(vs_fixed=difference(noisy[k], noisy['fixed145']),
                         vs_prefix=difference(noisy[k], noisy['prefix']),
                         finite=difference(finite[k], finite['base'])) for k in MODES}
        record = dict(plan=plan, finite=finite, awgn=noisy, delta=delta, receiver=audit,
                      seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_reserved()//2**20)
        write(folder/'partial.json', record)
        print(args.scene, args.stage, args.layout, 'draws', len(draws['prefix']),
              {k: d['vs_fixed'] for k, d in delta.items()}, round(record['seconds'], 1), flush=True)
    record['archive_fixed_delta'] = difference(noisy['fixed145'], original['awgn']['protected'])
    record['archive_same_packets'] = plan['packet_digests'] == original['plan']['packet_digests']
    write(folder/'complete.json', record)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--layout', choices=('uniform', 'b80'), required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--decode-limit', type=int, default=2048)
    with stable_rasterization(512*2**20):
        evaluate(parser.parse_args())
