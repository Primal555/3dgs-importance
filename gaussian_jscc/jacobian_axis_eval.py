"""已知组内方向及相对倍率的诊断。完整重发、独立估块尺度、逐视角配对渲染。"""
from dataclasses import replace
import time

import torch

from .context_wire_experiment import receive
from .direction_distill_replay import packet_digest, real_views
from .enhancement_energy import components
from .enhancement_energy_eval import tune_decoder
from .execution_chunks import profile_chunks
from .independent_direction import pad_blocks
from .jacobian_axis import known_map
from .jacobian_axis_probe import VERSION, fingerprint, pin_packet, replay_packet, settings
from .mean_direction_model import grouped
from .online_geometry_scene import _decode_batches, decoded_scene
from .online_geometry_training import digest, read, write
from .power_cross_eval import paired
from .power_cross_probe import compare_slice, options
from .progressive_power import energy_error, section, transform
from .progressive_power_cache import delivery
from .progressive_power_eval import difference, scores
from .spatial_protection import render_errors
from .stable_raster import stable_rasterization


def designs(stage, *, capacity=False):
    """以逐段自身选向为中心，单次只替换一段。所有组合沿用同一组倍率。"""
    if capacity:
        if stage not in (2, 3):
            raise ValueError('选向范围检查仅针对增强层')
        return dict(protected=None, matched=['network']*stage,
                    **{label: ['network']+[label]*(stage-1)
                       for label in ('cap30', 'cap60', 'cap90', 'energy')})
    own = [f'q{k}' for k in range(1, stage+1)]
    modes = dict(protected=None, matched=['network']*stage, own=own)
    if stage > 1:
        modes['last_only'] = ['network']*(stage-1)+[own[-1]]
    for k in range(1, min(2, stage)+1):
        for opt in [f'q{i}' for i in range(k+1, 4)]+['pool']:
            labels = list(own)
            labels[k-1] = opt
            modes[f's{k}_{opt}'] = labels
    if stage > 1:
        modes['pool'] = ['pool']*stage
    modes['energy'] = ['energy']*stage
    return modes


def transmit(x, counts, frames, bank, labels, variance=None, audit=False):
    """整档三段共用物理块边界，仅在分段内部做方向投影。"""
    packed, live = pad_blocks(x, counts)
    result = torch.empty_like(packed)
    stats = []
    for k, (module, selection) in enumerate(zip(bank, labels, strict=True), 1):
        part = packed[..., section(k)]
        axes, ratio = frames[k][selection], frames[k]['ratio']
        common = module.basis[:, :module.rank]
        mapped, _ = known_map(part, live, common, axes, ratio, variance)
        if audit:
            def energy(a):
                return components(*grouped(a, live), live, common, axes, None)[0]
            before, after = energy(part), energy(mapped)
            stats.append(torch.stack([energy_error(part, mapped), (after-before).sum(), part.square().sum()]))
        result[..., section(k)] = mapped
    return result[live], torch.stack(stats) if audit else None


class Replay:
    def __init__(self, raw, frames, bank):
        self.raw = raw
        self.frames = frames
        self.bank = bank
        self.splits = [0]+raw.counts.cumsum().tolist()
        self.measured = {}

    def apply(self, x, labels, chunk, variance=None, audit=False, limit=None):
        n = len(self.raw.counts) if limit is None else limit
        z = torch.empty_like(x[:self.splits[n]])
        records = []
        for i in range(0, n, chunk):
            end = min(i+chunk, n)
            sl = slice(self.splits[i], self.splits[end])
            counts = self.raw.counts[i:end]
            selected = {k: {name: v[i:end] for name, v in d.items()} for k, d in self.frames.items()}
            out, parts = transmit(x[sl], counts, selected, self.bank, labels, variance, audit)
            z[sl] = out
            if audit:
                records.append(parts)
        if audit:
            records = torch.stack(records)
            for k, r in enumerate(records.unbind(1), 1):
                drift = float(r[:, 0].max())
                if not drift < 3e-6:
                    raise ValueError(f'q{k} 分段能量不守恒，偏差 {drift}')
                self.measured[k] = dict(peak_drift=drift, moved=float(r[:, 1].sum()/r[:, 2].sum()))
        return z


def bundle(root, plan, z, device):
    folder = root/'fit'/plan['scene']
    report = read(folder/'complete.json')
    k = plan['stage']
    archived = report['plans'][str(k)]
    checksum = digest(folder/'frames.pt')
    if (report['check'] != VERSION or report['sha256'] != checksum
            or any(plan[x] != archived[x] for x in ('prefix', 'base', 'scene', 'ply', 'stage', 'views',
                                                    'draws', 'geometry_draw', 'tier_hash', 'uses', 'geometry'))
            or archived['hashes'] != [fingerprint(z[:, section(t)]) for t in range(1, k+1)]):
        raise ValueError('方向、样本或预算不匹配')
    data = torch.load(folder/'frames.pt', mmap=True, weights_only=True, map_location='cpu')
    frames = {i: {label: item.to(device) for label, item in values.items()}
              for i, values in data.items() if i <= k}
    return frames, checksum, archived


def report(rows, stage):
    ref = rows['protected']
    pairs = {}
    for key, row in rows.items():
        pairs[key] = dict(vs_protected=paired(row['awgn'], ref['awgn'], row['finite'], ref['finite']),
                          second_vs_protected=difference(row['second'], ref['second']))
        for control in ['matched', 'own', 'pool' if stage > 1 else 's1_pool']:
            if control in rows:
                base = rows[control]
                pairs[key]['vs_'+control] = difference(row['awgn'], base['awgn'])
                pairs[key]['second_vs_'+control] = difference(row['second'], base['second'])
    return pairs


@torch.no_grad()
def evaluate(args, *, capacity=False):
    folder = args.results/'eval'/args.scene/f'q{args.stage}'
    folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    geo, attr, scene, config, specs, bank, plan = settings(args)
    tx, rx, _ = delivery(args, geo, attr, scene, config, specs, plan)
    raw, z = tx.clean, tx.clean.received
    n, device = len(raw.counts), z.device
    seed = plan['geometry_draw']+30000000
    other_packet, second = receive(geo, attr, scene, tx, seed, plan['fields'])
    del geo, other_packet
    frames, checksum, prior = bundle(args.results, plan, z, device)
    path = args.results/'probe'/args.scene/f'q{args.stage}'/'packet.pt'
    if 'packet_file' not in prior:
        raise ValueError('需要先固化验证收包并重新检查独立视角的响应')
    current_unit = rx.unit
    rx = replay_packet(path, rx, prior['packet_file'])
    plan['packet_file'] = prior['packet_file']
    plan['coordinate_replay_max'] = float((rx.unit-current_unit).abs().amax())
    del current_unit
    path = folder/'second.pt'
    if capacity:
        history = args.results/'source'/'eval'/args.scene/f'q{args.stage}'
        prev = read(history/'complete.json')
        plan['second_file'] = prev['plan']['second_file']
        second = replay_packet(history/'second.pt', second, plan['second_file'])
    elif (folder/'progress.json').exists():
        plan['second_file'] = read(folder/'progress.json')['plan']['second_file']
        second = replay_packet(path, second, plan['second_file'])
    else:
        plan['second_file'] = pin_packet(path, second)
    noise = [tx.draw(attr, draw).received.sub_(z) for draw in plan['draws']]
    packets = [packet_digest(z, eps, rx) for eps in noise]
    if packets[:2] != prior['test_packets'] or fingerprint(tx.ids) != prior['ids']:
        raise ValueError('实际噪声、坐标收包或高斯顺序发生变化')
    modes = designs(args.stage, capacity=capacity)
    plan.update(check=VERSION, fitted=checksum, packet_digests=packets,
                second_geometry_draw=seed, second_attribute_draw=plan['draws'][0],
                second_digest=packet_digest(z, noise[0], second), choices=modes,
                cost='实际 JSCC 复信道使用次数，正档顺序和块长已知。诊断组免费共享方向与倍率。',
                control='protected 双端独立。其余都给真实方向与相对倍率，仍从带噪观测估计块尺度。')
    paths = real_views(scene, plan['views'], args.device)
    ref_bytes = sum(x.numel()*x.element_size() for _, a, b in paths for x in (a, b))
    available = torch.cuda.mem_get_info(device)[0]+torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device)
    if ref_bytes+5*z.element_size()*z.numel()+4*2**30 < available:
        paths = [(cam, a.to(device), b.to(device)) for cam, a, b in paths]
    plan['reference_device'] = str(paths[0][1].device)
    decode, profile = tune_decoder(attr, raw, rx, n)
    ref = next(_decode_batches(attr, raw, rx, min(decode, args.chunk), rx.unit))[-1]
    compare_slice(ref, next(_decode_batches(attr, raw, rx, decode, rx.unit))[-1], len(ref))
    del ref
    link = Replay(raw, frames, bank)
    var = float(rx.power)*.5

    def trial(size):
        y = link.apply(z, modes['matched'], size, limit=size)
        return link.apply(y+noise[0][:len(y)], modes['matched'], size, var, limit=size)

    chunk = profile_chunks(device, 'wire', trial, first=min(args.chunk, n), total=n, full_batch=False, repeats=2)
    ref = trial(min(args.chunk, chunk))
    compare_slice(ref, trial(chunk), len(ref))
    del ref
    plan.update(wire_chunk=chunk, decode_profile=profile, decode_chunk=decode)
    print('chunks', decode, chunk, profile, flush=True)

    def errors(recovered, channel):
        nonlocal decode
        packet = replace(raw, received=recovered)
        while True:
            try:
                points = decoded_scene(attr, packet, channel, decode)
                break
            except torch.cuda.OutOfMemoryError:
                if decode == 1:
                    raise
                plan.setdefault('decode_oom', []).append(decode)
                decode = max(1, decode//2)
                plan['decode_chunk'] = decode
        if paths[0][1].device.type == 'cuda':
            return render_errors([points], scene, paths)
        parts = []
        for i in range(0, len(paths), 8):
            batch = [(cam, a.to(device), b.to(device)) for cam, a, b in paths[i:i+8]]
            parts.append(render_errors([points], scene, batch))
        return torch.cat(parts)

    rows = {}
    if capacity:
        plan['capacity'] = 'q1 保持原网络。只改变增强段的方向，接收端已知收发方向和倍率。'
        if (read(args.results/'fit'/args.scene/'complete.json')['source'] != prev['plan']['fitted']
                or any(prev['plan'][k] != plan[k] for k in ('check', 'packet_digests', 'second_digest',
                                                            'base', 'prefix', 'views', 'uses', 'tier_hash'))
                or any(prev['plan']['choices'][k] != modes[k] for k in ('protected', 'matched'))):
            raise ValueError('容量检查的参照与当前回放不匹配')
        rows = {name: prev['results'][name] for name in ('protected', 'matched')}
    if (folder/'progress.json').is_file():
        last = read(folder/'progress.json')
        if any(last['plan'][k] != plan[k] for k in ('check', 'fitted', 'choices', 'packet_digests', 'second_digest')):
            raise ValueError('恢复评估时样本、方向或受控变量发生变化')
        rows = last['results']
    original = transform(z, raw.tiers, raw.counts, bank, None, min(chunk, prior['chunks']['send']))
    for name, labels in modes.items():
        if name in rows:
            continue
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        if labels is None:
            sent = original
            audit = {}
        else:
            link.measured = {}
            sent = link.apply(z, labels, chunk, audit=True)
            audit = link.measured
            if name == 'matched':
                torch.testing.assert_close(original, sent, rtol=2e-4, atol=3e-5)
                plan['matched_tx_max_error'] = float((original-sent).abs().amax())
                sent = original

        def recover(obs, variance):
            if labels is None:
                return transform(obs, raw.tiers, raw.counts, bank, variance, min(chunk, prior['chunks']['receive']))
            return link.apply(obs, labels, chunk, variance)
        restored = recover(sent, 0.)
        inverse = float((restored-z).abs().amax())
        if not torch.allclose(restored, z, atol=1e-4, rtol=2e-5):
            raise FloatingPointError(f'{name} 有限符号无噪声恢复失败 {inverse}')
        clean = scores(errors(restored, replace(rx, power=0.)))
        del restored
        current = scores(torch.cat([errors(recover(sent+eps, var), rx) for eps in noise], 1))
        second_scores = scores(errors(recover(sent+noise[0], float(second.power)*.5), second))
        rows[name] = dict(awgn=current, finite=clean, second=second_scores, inverse_max=inverse, energy=audit,
                          seconds=time.monotonic()-t0, peak_mib=torch.cuda.max_memory_allocated()//2**20)
        result = dict(plan=plan, results=rows, comparisons=report(rows, args.stage), seconds=time.monotonic()-start)
        write(folder/'progress.json', result)
        print(scene.name, args.stage, name, difference(current, rows['protected']['awgn']),
              round(rows[name]['seconds'], 1), 's', rows[name]['peak_mib'], 'MiB', flush=True)
        del sent
    if set(rows) != set(modes):
        raise ValueError('配对回放缺少结果')
    write(folder/'complete.json', dict(plan=plan, results=rows, comparisons=report(rows, args.stage),
                                       seconds=time.monotonic()-start))


if __name__ == '__main__':
    with stable_rasterization(512*2**20):
        args = options(allow_capacity=True)
        evaluate(args, capacity=args.capacity)
