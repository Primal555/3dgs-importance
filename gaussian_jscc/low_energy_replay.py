"""同一发射块分别打开低能量和其余方向，测量真实渲染和独立接收。"""
from dataclasses import replace
import sys
import time

import torch

from .direction_distill_replay import packet_digest, real_views
from .enhancement_energy_eval import tune_decoder
from .execution_chunks import profile_chunks
from .independent_direction import pad_blocks
from .jacobian_axis_probe import fingerprint, replay_packet, settings
from .low_energy_axes import VERSION, archive
from .mean_direction_model import grouped
from .mean_power import gain_map
from .online_geometry_scene import _decode_batches, decoded_scene
from .online_geometry_training import digest, read, write
from .power_cross_probe import compare_slice, options
from .progressive_power import energy_error, section
from .progressive_power_cache import delivery
from .progressive_power_eval import scores
from .spatial_protection import render_errors
from .stable_raster import stable_rasterization


def split_gain(x, live, common, frame, ratio, mask, variance=None):
    detail_rank = mask.sum(-1, keepdim=True).to(x.dtype)
    return gain_map(*grouped(x, live), live, common, frame*mask.unsqueeze(-2), ratio,
                    variance, detail_rank=detail_rank)[0]


def contributions(off, low, high, both):
    """分别平均先开、后开的增量。交互项单列，两个贡献相加等于实际总变化。"""
    cross = both-low-high+off
    return dict(low=low-off+cross*.5, high=high-off+cross*.5, interaction=cross,
                both=both-off, low_only=low-off, high_only=high-off)


def attribution(rows):
    report = {}
    for kind in ('awgn', 'second', 'finite'):
        for metric in ('source', 'photo'):
            def value(key):
                return rows[key][kind]['mean'][metric]
            detail = {}
            for name in ('network', 'energy'):
                detail[name] = contributions(value('off'), value(name+'_low'),
                                             value(name+'_high'), value(name+'_all'))
            detail['change'] = {k: v-detail['network'][k] for k, v in detail['energy'].items()}
            report[kind+'_'+metric] = detail
    return report


class Bands:
    def __init__(self, counts, layers, data):
        self.offsets = [0]+counts.cumsum().tolist()
        self.counts, self.layers, self.data = counts, layers, data

    def apply(self, x, key, chunk, variance=None, *, limit=None, measure=False):
        n = len(self.counts) if limit is None else limit
        out = torch.empty_like(x[:self.offsets[n]])
        errors = []
        name, band = ('energy', 'off') if key == 'off' else key.split('_')
        for start in range(0, n, chunk):
            end = min(start+chunk, n)
            ids = slice(start, end)
            rows = slice(self.offsets[start], self.offsets[end])
            packed, live = pad_blocks(x[rows], self.counts[ids])
            received = torch.empty_like(packed)
            for k, layer in enumerate(self.layers, 1):
                source = packed[..., section(k)]
                data = self.data[k]
                low = data[name+'_low'][ids]
                if band == 'off':
                    mask = torch.zeros_like(low)
                elif band == 'all':
                    mask = torch.ones_like(low)
                elif band in ('high', 'low'):
                    mask = ~low if band == 'high' else low
                else:
                    raise ValueError('未知能量分组')
                u = data[name][ids]
                common = layer.basis[:, :layer.rank]
                mapped = split_gain(source, live, common, u, data['ratio'][ids], mask, variance)
                received[..., section(k)] = mapped
                if measure:
                    errors.append(energy_error(source, mapped))
            out[rows] = received[live]
        if measure:
            drift = torch.stack(errors).view(-1, len(self.layers)).amax(0)
            if not (drift < 3.e-6).all():
                raise ValueError('物理块分段能量不守恒')
            self.drift = drift.tolist()
        return out


def load_bands(job, plan, bank, counts, device):
    folder = job/'split'/plan['scene']
    record = read(folder/'complete.json')
    fit = job/'source'/'fit'/plan['scene']/'frames.pt'
    if (record['version'] != VERSION or record['frames'] != plan['fitted']
            or record['sha256'] != digest(folder/'bands.pt') or record['frames'] != digest(fit)):
        raise ValueError('分带方向与校准记录不匹配')
    data = archive(folder/'bands.pt')
    frames = archive(fit)
    keep = {}
    for k in range(1, len(bank)+1):
        keep[k] = {label: item.to(device) for label, item in data[k].items()}
        keep[k]['ratio'] = frames[k]['ratio'].to(device)
    return Bands(counts, bank, keep), record['sha256']


def second_packet(path, rx, checksum):
    if digest(path) != checksum:
        raise ValueError('第二份收包校验失败')
    state = torch.load(path, weights_only=True, map_location='cpu')
    fields = {k: state[k].to(getattr(rx, k).device) for k in ('unit', 'gains', 'frame')}
    return replace(rx, **fields, power=state['power'])


@torch.no_grad()
def evaluate(args, phase):
    job = args.results
    src = job/'source'
    folder = job/phase/args.scene/f'q{args.stage}'
    folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    previous = src/'eval'/args.scene/f'q{args.stage}'
    archive_run = read(previous/'complete.json')
    prior = archive_run['plan']
    geo, attr, scene, config, specs, bank, plan = settings(args)
    tx, rx, _ = delivery(args, geo, attr, scene, config, specs, plan)
    del geo
    raw = tx.clean
    z, n = raw.received, len(raw.counts)
    device = z.device
    for field in ('stage', 'prefix', 'base', 'checkpoint_step', 'ply', 'split', 'geometry',
                  'scene', 'views', 'draws', 'tier_hash', 'segments', 'uses', 'snr_db', 'geometry_draw'):
        if plan[field] != prior[field]:
            raise ValueError('前次对照口径发生变化 '+field)
    probe = src/'probe'/args.scene/f'q{args.stage}'
    if fingerprint(tx.ids) != read(probe/'complete.json')['ids']:
        raise ValueError('高斯行发生变化')
    rx = replay_packet(probe/'packet.pt', rx, prior['packet_file'])
    second = second_packet(previous/'second.pt', rx, prior['second_file'])
    noise = [tx.draw(attr, draw).received.sub_(z) for draw in plan['draws']]
    if ([packet_digest(z, eps, rx) for eps in noise] != prior['packet_digests']
            or packet_digest(z, noise[0], second) != prior['second_digest']):
        raise ValueError('属性噪声或几何收包与前次不一致')
    link, checksum = load_bands(job, prior, bank, raw.counts, device)
    plan.update(check=VERSION, phase=phase, bands=checksum, prior=digest(previous/'complete.json'),
                packet_digests=prior['packet_digests'], second_digest=prior['second_digest'])
    paths = real_views(scene, plan['views'], args.device)
    size = sum(t.numel()*t.element_size() for _, a, b in paths for t in (a, b))
    available = torch.cuda.mem_get_info(device)[0]+torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device)
    if size+6*z.numel()*z.element_size()+5*2**30 < available:
        paths = [(cam, a.to(device), b.to(device)) for cam, a, b in paths]
    plan['reference_device'] = str(paths[0][1].device)
    receiver = None
    if phase == 'receive':
        from .low_energy_receiver import Independent
        receiver = Independent(job, args.scene, bank, raw.counts, device)
        plan['receiver'] = receiver.metadata
        modes = ['current']+(['prefix'] if args.stage > 1 else [])
        plan['cost'] = '只读取实际 JSCC 码字和已知块边界。接收估计器在另外两个场景校准，无额外传输。'
    else:
        modes = ['off', 'network_low', 'network_high', 'energy_low', 'energy_high',
                 'network_all', 'energy_all']
        plan['cost'] = '分带归因，已知准确投影和相对倍率，估计物理块缩放。方向和分组不计费。'

    def trial(chunk):
        sent = link.apply(z, 'energy_low', chunk, limit=chunk)
        return link.apply(sent+noise[0][:len(sent)], 'energy_low', chunk, float(rx.power)*.5, limit=chunk)

    wire = profile_chunks(device, 'wire', trial, first=min(args.chunk, n), total=n,
                          full_batch=False, repeats=2)
    ref = trial(min(args.chunk, wire))
    compare_slice(ref, trial(wire), len(ref))
    del ref
    decode, profile = tune_decoder(attr, raw, rx, n)
    ref = next(_decode_batches(attr, raw, rx, min(decode, args.chunk), rx.unit))[-1]
    compare_slice(ref, next(_decode_batches(attr, raw, rx, decode, rx.unit))[-1], len(ref))
    del ref
    print(scene.name, args.stage, 'decode', decode, '/', n, 'wire', wire, 'profile', profile, flush=True)
    plan.update(wire_chunk=wire, decode_profile=profile, decode_chunk=decode)

    def render(signal, channel):
        nonlocal decode
        while True:
            try:
                points = decoded_scene(attr, replace(raw, received=signal), channel, decode)
                break
            except torch.cuda.OutOfMemoryError:
                if decode == 1:
                    raise
                plan.setdefault('decode_oom', []).append(decode)
                decode = max(1, decode//2)
                plan['decode_chunk'] = decode
        if paths[0][1].device.type == 'cuda':
            return render_errors([points], scene, paths)
        return torch.cat([render_errors([points], scene, [(cam, a.to(device), b.to(device))
                          for cam, a, b in paths[i:i+8]]) for i in range(0, len(paths), 8)])

    rows = {}
    if (folder/'progress.json').is_file():
        last = read(folder/'progress.json')
        keys = ('check', 'bands', 'prior', 'phase', 'packet_digests', 'second_digest', 'receiver')
        if any(last['plan'].get(k) != plan.get(k) for k in keys):
            raise ValueError('续测条件不同')
        rows = last['results']
    for mode in modes:
        if mode in rows:
            continue
        tick = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        key = 'energy_all' if receiver else mode
        sent = link.apply(z, key, wire, measure=True)
        stats = []

        def replay(sample, channel, *, measure=False):
            eps = noise[sample] if sample is not None else None
            wave = sent if eps is None else sent+eps
            variance = float(channel.power)*.5
            if receiver is None:
                decoded = link.apply(wave, key, wire, variance)
                if eps is None:
                    torch.testing.assert_close(decoded, z, atol=1.e-4, rtol=2.e-5)
            else:
                decoded, axes = receiver.restore(wave, variance, mode, sample)
                if measure:
                    stats.append(receiver.metrics(axes, link.data))
                del axes
            return render(decoded, channel)

        finite = scores(replay(None, replace(rx, power=0.)))
        awgn = scores(torch.cat([replay(i, rx, measure=True) for i in range(len(noise))], 1))
        other = scores(replay(0, second))
        row = dict(finite=finite, awgn=awgn, second=other, drift=link.drift, overlap=stats,
                   seconds=time.monotonic()-tick, peak_mib=torch.cuda.max_memory_allocated()//2**20)
        if mode in ('network_all', 'energy_all'):
            ref = archive_run['results']['energy' if mode == 'energy_all' else 'matched']
            error = max(abs(a[m]-b[m]) for k in ('finite', 'awgn', 'second')
                        for a, b in zip(row[k]['draws'], ref[k]['draws'], strict=True)
                        for m in ('photo', 'source'))
            row['rotation_max_db'] = error
            if error > .001:
                raise ValueError(f'完整子空间旋转改变了前次配对回放 {error}')
        rows[mode] = row
        del sent
        write(folder/'progress.json', dict(plan=plan, results=rows))
        print(scene.name, args.stage, mode, awgn['mean'], round(row['seconds'], 1), 's',
              row['peak_mib'], 'MiB', flush=True)
    if set(modes) != set(rows):
        raise ValueError('缺少检查组')
    summary = attribution(rows) if receiver is None else receiver.profile
    write(folder/'complete.json', dict(plan=plan, results=rows, summary=summary, seconds=time.monotonic()-start))


if __name__ == '__main__':
    phase = sys.argv.pop(1)
    if phase not in ('replay', 'receive'):
        raise ValueError('无效的检查阶段')
    with stable_rasterization(512*2**20):
        evaluate(options(), phase)
