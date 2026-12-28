"""在配对的完整 G2 交付上验证共享矩阵，并测量四个终点推动 q1 后的跨档画质变化。"""
from copy import deepcopy
from dataclasses import replace
import time

import torch

from .block_direction import Segment
from .context_wire_experiment import receive
from .direction_distill_replay import packet_digest, real_views
from .enhancement_energy_eval import tune_decoder
from .independent_direction import pad_blocks
from .online_geometry_scene import _decode_batches, decoded_scene
from .online_geometry_training import digest, load, read, write
from .power_cross import ENDPOINTS, VERSION, SharedLink, move_q1, vector
from .power_cross_probe import compare_slice, options, tuned
from .progressive_power import energy_error, section, transform
from .progressive_power_cache import delivery, freeze
from .progressive_power_eval import difference, scores
from .spatial_protection import render_errors
from .stable_raster import stable_rasterization


def variants(bank, bundle):
    yield 'protected', bank, None, None
    yield 'prefix', bank[:-1], None, None
    if len(bank) == 1:
        yield 'fixed145', bank, 1.45, None
    device = vector(bank[0]).device
    for name, matrix in bundle['matrices'][f'q{len(bank)}'].items():
        yield name, bank[:-1], None, SharedLink(matrix.to(device))
    origin = bundle['origin'].to(device)
    for endpoint in ENDPOINTS:
        model = deepcopy(bank[0])
        move_q1(model, origin, bundle['steps'][endpoint].to(device))
        yield 'step_'+endpoint, [model, *bank[1:]], None, None


def block_link(x, q, counts, stage, layers, fixed, link, variance, exact=None):
    """每次处理若干完整物理块，保留混档时本段为空的块。精确尺度只用于诊断。"""
    if exact is not None and (link is None or variance is None):
        raise ValueError('精确尺度只用于共享矩阵的接收诊断')
    result = transform(x, q, counts, layers, variance, len(counts), fixed=fixed)
    stats = {}
    if link is None:
        return result, stats
    seg = Segment.from_packet(q, counts, stage)
    if not len(seg.rows):
        return result, stats
    sl = section(stage)
    raw, live = pad_blocks(x[seg.rows, sl], seg.counts[seg.counts > 0])
    if variance is None:
        mapped, scale = link.send(raw, live)
        stats['drift'] = energy_error(raw, mapped)
    elif exact is None:
        mapped, scale, invalid = link.receive(raw, live, variance)
        stats['fallbacks'] = invalid.sum()
    else:
        scale = exact
        mapped = (raw @ link.inverse)*scale[:, None, None]
    result[seg.rows, sl] = mapped[live]
    stats['scale'] = scale
    return result, stats


class Wire:
    """固定同一档位表和边界。每种方法只编码一次，两种接收条件共享发送波形。"""

    def __init__(self, packet, stage, layers, fixed, link, chunk):
        self.packet, self.chunk = packet, chunk
        self.options = (stage, layers, fixed, link)
        self.sent = torch.empty_like(packet.received)
        self.scale = {}
        drift = []
        for i, rows, counts in self.parts():
            out, info = block_link(packet.received[rows], packet.tiers[rows], counts, *self.options, None)
            self.sent[rows] = out
            if info:
                self.scale[i] = info['scale']
                drift.append(info['drift'])
        self.drift = float(torch.stack(drift).amax()) if drift else 0.
        if not self.drift < 3.e-6:
            raise FloatingPointError('发送段与未保护段的块能量不一致')

    def parts(self):
        start = 0
        for i in range(0, len(self.packet.counts), self.chunk):
            counts = self.packet.counts[i:i+self.chunk]
            stop = start+int(counts.sum() if hasattr(counts, 'sum') else sum(counts))
            yield i, slice(start, stop), counts
            start = stop

    def recover(self, noise, variance, *, diagnostic=False):
        result = torch.empty_like(self.sent)
        errors, fallbacks = [], []
        for i, rows, counts in self.parts():
            obs = self.sent[rows]
            if noise is not None:
                obs = obs+noise[rows].to(obs.device)
            out, info = block_link(obs, self.packet.tiers[rows], counts, *self.options, variance,
                                   exact=self.scale.get(i) if diagnostic else None)
            result[rows] = out
            # 估计分支完成接收后才读取真值计量误差。
            if info and not diagnostic:
                errors.append(info['scale']/self.scale[i]-1)
                fallbacks.append(info['fallbacks'])
        audit = {}
        if errors:
            e = torch.cat(errors)
            audit = dict(scale_relative_rmse=float(e.square().mean().sqrt()),
                         scale_relative_p99=float(e.abs().quantile(.99)),
                         fallback_blocks=int(torch.stack(fallbacks).sum()), blocks=len(e))
        return result, audit


def paired(a, ref, finite, ref_finite):
    errors, original = [torch.as_tensor(v['mse'], dtype=torch.float64) for v in (a, ref)]
    clean, baseline = [torch.as_tensor(v['mse'], dtype=torch.float64) for v in (finite, ref_finite)]
    gain = 10*(original.clamp_min(1.e-15).log10()-errors.clamp_min(1.e-15).log10())
    output = dict(db=difference(a, ref), trials=gain.mean(0).tolist(),
                  view_win_rate=(gain.mean(1) > 0).double().mean(0).tolist())
    for i, name in enumerate(('source', 'photo')):
        gap = float((original-baseline)[:, :, i].mean())
        left = float((errors-clean)[:, :, i].mean())
        output[name] = dict(noise_mse=left, ref_noise_mse=gap,
                            recovered_fraction=1-left/gap if gap > 0 else None)
    return output


def archive(folder, plan, rows, finish=False):
    ref = rows['protected']
    a, b = {}, {}
    for key, record in rows.items():
        diag = key.endswith('_exact')
        primary = paired(record['awgn'], ref['awgn'], record['finite'], ref['finite'])
        other = difference(record['second_packet'], ref['second_packet'])
        results = dict(primary=primary, second_packet_db=other)
        if key.startswith('step_'):
            b[key[5:]] = results
        else:
            if diag:
                results['exact_minus_estimated_db'] = difference(record['awgn'], rows[key[:-6]]['awgn'])
            a[key] = results
    write(folder/('complete.json' if finish else 'progress.json'),
          dict(plan=plan, results=rows, energy=a, q1_update=b))


@torch.no_grad()
def evaluate(args):
    folder = args.results/'eval'/args.scene/(args.layout if args.layout != 'uniform' else f'q{args.stage}')
    folder.mkdir(exist_ok=True, parents=True)
    bundle_path = args.results/'fit'/'bundle.pt'
    checksum = digest(bundle_path)
    if checksum != read(bundle_path.with_name('complete.json'))['bundle_sha256']:
        raise ValueError('校准文件校验失败')
    bundle = load(bundle_path)
    start = time.monotonic()
    geo, attr, scene, config, specs, bank, plan = freeze(args, False)
    if (bundle['version'] != VERSION or bundle['prefix'][:args.stage] != plan['prefix']
            or bundle['base'][:args.stage] != plan['base'] or not torch.equal(vector(bank[0]).cpu(), bundle['origin'])):
        raise ValueError('权重或拟合版本不一致')
    tx, rx, _ = delivery(args, geo, attr, scene, config, specs, plan)
    raw, z = tx.clean, tx.clean.received
    n = len(raw.counts)
    # 只更换坐标与块增益收包。属性复用第一次抽样，用来观察结论是否依赖第一份收包。
    seed = plan['geometry_draw']+30000000
    second_packet, other = receive(geo, attr, scene, tx, seed, plan['fields'])
    del geo, second_packet
    store = 'cpu' if z.numel()*z.element_size()*len(specs) > 2**30 else z.device
    noise = [tx.draw(attr, draw).received.sub_(z).to(store) for draw in plan['draws']]
    plan.update(check=VERSION, bundle_sha256=checksum, packet_digests=[packet_digest(z, e, rx) for e in noise],
                second_geometry_draw=seed, second_attribute_draw=plan['draws'][0],
                second_digest=packet_digest(z, noise[0], other),
                comparison='只关闭属性噪声得到 finite。每个条件沿用同一收包、相机和增量段功率。'
                           '带 _exact 的条件仅诊断逆尺度误差。其余条件不提供发送端尺度。')
    views = real_views(scene, plan['views'], args.device)
    ref_bytes = sum(x.numel()*x.element_size() for _, a, b in views for x in (a, b))
    available = torch.cuda.mem_get_info(z.device)[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
    if ref_bytes+5*z.element_size()*z.numel()+4*2**30 < available:
        views = [(cam, a.to(z.device), b.to(z.device)) for cam, a, b in views]
    plan['reference_device'] = str(views[0][1].device)
    decode, profile = tune_decoder(attr, raw, rx, n)
    plan.update(decode_profile=profile, decode_chunk=decode)
    ref = next(_decode_batches(attr, raw, rx, min(decode, args.chunk), rx.unit))[-1]
    compare_slice(ref, next(_decode_batches(attr, raw, rx, decode, rx.unit))[-1], len(ref))
    del ref
    print(args.scene, args.layout, args.stage, 'decode', decode, profile, flush=True)

    def wire_trial(size):
        counts = raw.counts[:size]
        rows = slice(0, int(sum(counts)))
        sent = transform(z[rows], raw.tiers[rows], counts, bank, None, size)
        return transform(sent+noise[0][rows].to(z.device), raw.tiers[rows], counts,
                         bank, float(rx.power)*.5, size)

    # 速度实测时也为已经发出的波形和最终接收结果留出各一份完整存储。
    buffers = [torch.empty_like(z) for _ in range(2)]
    chunk = tuned('wire', raw, args.chunk, wire_trial)
    ref = wire_trial(min(chunk, args.chunk))
    compare_slice(ref, wire_trial(chunk), len(ref))
    del ref, buffers
    plan['wire_chunk'] = chunk
    write(folder/'plan.json', plan)
    torch.cuda.reset_peak_memory_stats()

    def errors(observed, channel):
        nonlocal decode
        packet = replace(raw, received=observed)
        while True:
            try:
                points = decoded_scene(attr, packet, channel, decode)
                break
            except torch.cuda.OutOfMemoryError:
                if decode == 1:
                    raise
                print('decode OOM', decode, 'blocks', flush=True)
                plan.setdefault('decode_oom', []).append(decode)
                decode = max(1, decode//2)
                plan['decode_chunk'] = decode
            torch.cuda.empty_cache()
        out = []
        for j in range(0, len(views), 8):
            part = [(cam, src.to(z.device), photo.to(z.device)) for cam, src, photo in views[j:j+8]]
            out.append(render_errors([points], scene, part))
        return torch.cat(out)

    rows = {}
    if (folder/'progress.json').exists():
        old = read(folder/'progress.json')
        for field in ('check', 'bundle_sha256', 'packet_digests', 'second_digest', 'tier_hash', 'views', 'uses'):
            if plan[field] != old['plan'][field]:
                raise ValueError('续测时收包、预算或拟合已变化')
        rows = old['results']
    for name, layers, fixed, link in variants(bank, bundle):
        if name in rows and (not link or name+'_exact' in rows):
            continue
        wire = Wire(raw, args.stage, layers, fixed, link, chunk)
        restored, _ = wire.recover(None, 0.)
        inverse_max = float((restored-z).abs().amax())
        if not torch.allclose(restored, z, atol=1.e-4, rtol=2.e-5):
            raise FloatingPointError(f'{name} 有限符号逆变换误差 {inverse_max}')
        finite = scores(errors(restored, replace(rx, power=0.)))
        del restored
        for diagnostic in ([False, True] if link else [False]):
            key = name+('_exact' if diagnostic else '')
            metrics, audit = [], []
            for eps in noise:
                out, stats = wire.recover(eps, float(rx.power)*.5, diagnostic=diagnostic)
                metrics.append(errors(out, rx))
                audit.append(stats)
                del out
            out, second_audit = wire.recover(noise[0], float(other.power)*.5, diagnostic=diagnostic)
            second = scores(errors(out, other))
            del out
            current = scores(torch.cat(metrics, 1))
            rows[key] = dict(awgn=current, finite=finite, second_packet=second, diagnostics=audit,
                             second_audit=second_audit, inverse_max_abs=inverse_max,
                             peak_energy_error=wire.drift if link else None,
                             finite_delta=difference(finite, rows['protected']['finite']) if rows else None)
            plan.update(seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()//2**20)
            archive(folder, plan, rows)
            print(args.scene, args.layout, args.stage, key, current['mean'],
                  difference(current, rows['protected']['awgn']), round(plan['seconds'], 1), 'sec',
                  plan['peak_mib'], 'MiB', flush=True)
        del wire
    required = {'prefix', 'protected', 'free', 'free_exact', 'cap145', 'cap145_exact'}
    required.update('step_'+k for k in ENDPOINTS)
    if args.stage == 1:
        required.add('fixed145')
    if set(rows) != required:
        raise ValueError('配对条件缺失')
    archive(folder, plan, rows, finish=True)


if __name__ == '__main__':
    args = options()
    with stable_rasterization(512*2**20):
        evaluate(args)
