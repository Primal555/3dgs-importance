"""只读检查三档 G2 属性码字。按均匀档位发送原始场景，重放对应测试视角及噪声。"""
import gc
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from . import priority_exchange_experiment as exchange
from .attribute_resource_probe import SWAPS, audit, drop_axes, replace_fields
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import specs_for
from .data import Geometry, to_raw
from .displacement_evaluation import real_cost
from .online_geometry_scene import BLOCK, Packet, encode_block_batch, receiver_batches
from .online_geometry_training import load, psnr, read, render, write
from .pair_frame import source_order
from .priority_large import ORDER
from .priority_protected import endpoint
from .progressive_allocation_codec import allocated_packet
from .progressive_power import section
from .raw_allocation_evaluation import raw_source
from .stable_raster import stable_rasterization


@dataclass
class Receiver:
    unit: torch.Tensor
    geometry: Geometry
    gains: torch.Tensor
    variance: float

    @property
    def frame(self):
        return torch.cat((self.geometry.lower, self.geometry.span))

    @property
    def power(self):
        return self.variance*2


def configure(parser):
    exchange.configure(parser)
    parser.add_argument('--raw-run', type=Path, required=True)
    parser.add_argument('--digital-run', type=Path, required=True)
    parser.add_argument('--tier', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--scenes', nargs='+', default=['truck', 'playroom', 'bonsai', 'drjohnson'])
    parser.set_defaults(four_scenes=True, blocks=1536, detail_nodes=16384)


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def send_part(attr, scene, tier, start, stop):
    """全点同档时线序等于 Morton 顺序。按完整物理块切片，复用原信道和方向变换。"""
    raw = scene.raw[start*BLOCK:stop*BLOCK]
    device = attr.attr_mean.device
    q = torch.full((stop-start, BLOCK), tier, dtype=torch.long, device=device)
    if len(raw) % BLOCK:
        q[-1, len(raw) % BLOCK:] = 0
    code, gains, y, xyz = encode_block_batch(scene, attr, raw, q, start)
    live = q > 0
    direct = to_raw(attr.semantic.decode(y, live, xyz)[live], scene.geom, attr)
    counts = np.full(len(q), BLOCK, dtype=np.int64)
    counts[-1] = len(raw)-(len(q)-1)*BLOCK
    wave = attr.allocation_protection(code[live], q[live], counts, None)
    return wave, gains, direct


def send(attr, scene, tier, batch):
    n, device = len(scene.raw), attr.attr_mean.device
    order, _, counts = source_order(np.full(n, tier, dtype=np.int64))
    if not np.array_equal(order, np.arange(n)) or len(counts) != scene.blocks:
        raise ValueError('均匀档位出现非平凡的线序变化')
    tiers = torch.full((n,), tier, device=device, dtype=torch.long)
    attr.set_scene_geometry(scene.geom)
    wave = attr.attr_mean.new_empty(n, attr.prefix_widths[tier])
    direct = wave.new_empty(n, 59)
    gains = wave.new_empty(scene.blocks, tier)
    for i in range(0, scene.blocks, batch):
        j = min(scene.blocks, i+batch)
        points = slice(i*BLOCK, j*BLOCK)
        wave[points], gains[i:j], direct[points] = send_part(attr, scene, tier, i, j)
    return Packet(scene.grid/65535., counts, gains, tiers, wave, wave.numel()//2, True), direct


def observed(attr, packet, draw, chunk):
    """与 SenderCache.start_draw 相同的原始槽位，保留末块补齐所占的随机数。"""
    rng = torch.Generator(device=packet.received.device).manual_seed(draw+56)
    signal = torch.empty_like(packet.received)
    width = signal.size(-1)
    for i in range(0, len(packet.counts), chunk):
        count = min(chunk, len(packet.counts)-i)
        dst = slice(i*BLOCK, (i+count)*BLOCK)
        zero = signal.new_zeros(count, BLOCK, width)
        noise = attr.transmit(zero, 10., generator=rng).view(-1, width)
        torch.add(packet.received[dst], noise[:len(signal[dst])], out=signal[dst])
    return replace(packet, received=signal)


def decode(attr, packet, rx, batch, axes=None):
    """收端逐片逆保护和解码。屏蔽只改接收观测，保持噪声、XYZ 和块增益不变。"""
    attr.set_scene_geometry(rx.geometry)
    result = packet.received.new_empty(len(packet.tiers), 59)
    segment = section(packet.gains.shape[1])
    energy = result.new_zeros(2, dtype=torch.float64)
    for i, (rows, _, live, z, scales, q, xyz) in enumerate(receiver_batches(packet, rx, batch, rx.unit)):
        wire = packet.received[rows]
        if axes is not None:
            wire = drop_axes(wire, segment, axes)
            before = packet.received[rows, segment]
            energy[0] += (before-wire[:, segment]).square().sum(dtype=torch.float64)
            energy[1] += before.square().sum(dtype=torch.float64)
        counts = packet.counts[i*batch:i*batch+len(q)]
        z[live] = attr.allocation_protection(wire, packet.tiers[rows], counts, rx.variance)
        latent, _ = attr.receive(z, scales, q, xyz, 10., noise_variance=rx.variance)
        result[rows] = to_raw(attr.semantic.decode(latent, live, xyz)[live], rx.geometry, attr)
    return result, float(energy[0]/energy[1].clamp_min(1.e-30))


def ideal(packet, scene):
    return Receiver(torch.as_tensor(packet.points, dtype=packet.received.dtype, device=packet.received.device),
                    scene.geom, packet.gains, 0.)


def profile(attr, scene, tier, maximum, chunk):
    """先对齐标准发包和收包，再在同一批原始块上选最快的执行分片。"""
    from .online_geometry_scene import decoded_scene
    n = min(maximum, scene.blocks-1)
    short = min(n, 2*chunk)
    part = replace(scene, raw=scene.raw[:short*BLOCK], grid=scene.grid[:short*BLOCK],
                   order=np.arange(short*BLOCK))
    control, direct = allocated_packet(part, attr, torch.full((len(part.raw),), tier), 3, 10., 83,
                                        chunk, clean=True)
    sent, semantic = send(attr, part, tier, chunk)
    noisy = observed(attr, sent, 83, chunk)
    rx = ideal(sent, part)
    rx.variance = .05
    ref = decoded_scene(attr, control, rx, chunk)
    restored = decode(attr, noisy, rx, short)[0]
    for base, fast in ((control.received, noisy.received), (control.gains, noisy.gains),
                       (direct, semantic), (ref, restored)):
        torch.testing.assert_close(base, fast, atol=1.e-4, rtol=1.e-4)
    subset = replace(scene, raw=scene.raw[:n*BLOCK], grid=scene.grid[:n*BLOCK], order=np.arange(n*BLOCK))
    records = []
    baseline = None
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for size in sorted({min(chunk*k, n) for k in (16, 48)} | {n}):
            torch.cuda.reset_peak_memory_stats()
            try:
                begin = clock()
                tx, clean = send(attr, subset, tier, size)
                split = clock()
                received = observed(attr, tx, 83, chunk)
                side = ideal(tx, subset)
                side.variance = .05
                start = clock()
                actual = decode(attr, received, side, size)[0]
                finish = clock()
                values = (tx.received, tx.gains, clean, actual)
                if baseline is None:
                    baseline = values
                errors = [float((old-new).abs().max()) for old, new in zip(baseline, values)]
                valid = all(torch.allclose(old, new, atol=1.e-4, rtol=1.e-4) for old, new in zip(baseline, values))
                records.append(dict(batch=size, blocks=n, encode=split-begin, decode=finish-start,
                                    peak_mib=torch.cuda.max_memory_allocated()//2**20, max_abs=errors, valid=valid))
                del tx, clean, received, side, actual, values
            except torch.cuda.OutOfMemoryError:
                records.append(dict(batch=size, valid=False, reason='CUDA OOM'))
                break
    valid = [r for r in records if r['valid']]
    if not valid:
        raise RuntimeError(f'没有通过分片验证的配置 {records}')
    return dict(reference_max_abs=float((ref-restored).abs().max()), timing=records,
                encode=min(valid, key=lambda x: x['encode'])['batch'],
                decode=min(valid, key=lambda x: x['decode'])['batch'])


def targets(scene, spec, device):
    """原场景和照片只准备一次。逐视角顺序与 reference_views 一致。"""
    cameras, _ = scene.views(selected=spec.views)
    white = scene.record['white_background']
    references = []
    original = scene.raw.to(device)
    for name in spec.views:
        camera = cameras[name]
        with Image.open(camera.photo_path) as f:
            image = f.convert('RGB').resize((camera.image_width, camera.image_height))
        photo = torch.as_tensor(np.asarray(image, dtype=np.float32)/255., device=device).permute(2, 0, 1)
        source = render(original, camera, scene.degree, white)
        references.append((name, camera, source, photo))
    del original

    def measure(raw):
        rows = []
        for name, camera, source, photo in references:
            out = render(raw, camera, scene.degree, white)
            rows.append(dict(name=name, source_psnr=psnr(out, source), photo_psnr=psnr(out, photo)))
        return {k: sum(row[k] for row in rows)/len(rows) for k in ('photo_psnr', 'source_psnr')} | dict(views=rows)
    return measure


def evaluate(attr, scene, packet, rx, direct, measure, tier, batch, state, axes, seed):
    start = clock()
    probe, axes = audit(attr, scene, tier, packet, rx, state, seed, axes)
    probe_end = clock()
    actual, _ = decode(attr, packet, rx, batch)
    decoded = clock()
    metrics = dict(received=measure(actual))
    for name in SWAPS:
        metrics[name] = measure(replace_fields(actual, direct, name))
    del actual
    swap_end = clock()
    removed = {}
    for kind, a in axes.items():
        raw, removed[kind] = decode(attr, packet, rx, batch, a.to(packet.received))
        metrics['mask_'+kind] = measure(raw)
        del raw
    end = clock()
    print(scene.name, 'q', tier, 'variance', round(rx.variance, 5),
          {k: [round(v['source_psnr'], 4), round(v['photo_psnr'], 4)] for k, v in metrics.items()},
          'removed', removed, flush=True)
    return dict(metrics=metrics, probe=probe, removed=removed, variance=rx.variance,
                times=dict(probe=probe_end-start, decode=decoded-probe_end,
                           render_swaps=swap_end-decoded, masks=end-swap_end)), axes


def replay_error(measured, old, spec, fields):
    if (old['draw'] != spec.draw or old['snr_db'] != spec.snr or old['fields'] != fields
            or [v['name'] for v in old['received']['views']] != list(spec.views)
            or [v['name'] for v in measured['views']] != list(spec.views)):
        raise ValueError('q2 对照的视角、开销或噪声不匹配')
    return max(abs(a[k]-b[k]) for a, b in zip(measured['views'], old['received']['views'])
               for k in ('source_psnr', 'photo_psnr'))


def guarded(fn, options, trace):
    while True:
        try:
            return fn()
        except torch.cuda.OutOfMemoryError:
            if options['decode'] <= 16 and options['encode'] <= 16:
                raise
            trace.append(dict(reason='CUDA OOM', encode=options['encode'], decode=options['decode']))
        gc.collect()
        torch.cuda.empty_cache()
        for key in ('encode', 'decode'):
            options[key] = max(16, 16*(options[key]//32))
        print('CUDA OOM', trace[-1], 'retry', options['encode'], options['decode'], flush=True)


def inspect_scene(args, scene, bundle, state, manifest):
    name, tier = scene.name, args.tier
    model, attr, config = bundle[:3]
    folder = args.out/name
    folder.mkdir(exist_ok=True)
    specs = specs_for(scene, 'test', config, manifest['trials'], scenes=ORDER)
    n = len(scene.raw)
    fields = AllocationUses(scene, torch.full((n,), tier), 3).fields
    seed = 1207+ORDER.index(name)*200
    print(name, n, 'q', tier, 'views', len(specs[0].views), 'chunk', config.attribute_batch, flush=True)
    options = profile(attr, scene, tier, args.blocks, config.attribute_batch)
    print(name, 'profile', options, flush=True)
    write(folder/'profile.json', options)
    # 测速的最大分片与后续实际分片可不同。给坐标链路和光栅器的 CUDA 工作区归还闲置页。
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    trace = []
    tx, direct = guarded(lambda: send(attr, scene, tier, options['encode']), options, trace)
    if tx.attribute_uses != fields['attributes']:
        raise ValueError('属性实发符号数不一致')
    encode = clock()-start
    measure = targets(scene, specs[0], attr.attr_mean.device)
    pure = measure(direct)
    print(name, 'pure', pure['source_psnr'], pure['photo_psnr'], 'encode_seconds', encode, flush=True)
    exact = ideal(tx, scene)
    result, axes = guarded(lambda: evaluate(attr, scene, tx, exact, direct, measure, tier,
                                           options['decode'], state, None, seed), options, trace)
    result.update(pure=pure, axes={k: v.tolist() for k, v in axes.items()})
    write(folder/'finite.json', result)
    del result, exact
    torch.cuda.empty_cache()
    rows = []
    for i, spec in enumerate(specs):
        tag = folder/f'awgn_{i}.json'
        if tag.exists():
            row = read(tag)
            if row['draw'] != spec.draw or row['fields'] != fields:
                raise ValueError('重放的实验条件变化')
        else:
            start_rx = clock()
            attr.set_scene_geometry(scene.geom)
            side = model(tx.points, tx.counts, scene.geom, tx.gains, 10., spec.draw,
                         gain_counts=tx.gain_counts())
            if real_cost(tx, side) != fields:
                raise ValueError('真实收包与预期成本不匹配')
            rx = Receiver(side.unit, Geometry(side.frame[:3], side.frame[3:], 16), side.gains, float(side.power)*.5)
            del side
            packet = observed(attr, tx, spec.draw, config.attribute_batch)
            received = clock()
            row, _ = guarded(lambda: evaluate(attr, scene, packet, rx, direct, measure, tier,
                                             options['decode'], state, axes, seed), options, trace)
            row.update(fields=fields, draw=spec.draw, channel_seconds=received-start_rx)
            if tier == 2:
                ref = read(args.raw_run/name/'results.json')['q2']
                path = Path(ref.get('reused', args.raw_run/name/'q2'))/f'{i}.json'
                row['max_replay_db'] = replay_error(row['metrics']['received'], read(path), spec, fields)
                print(name, 'draw', spec.draw, 'q2 max replay dB', row['max_replay_db'], flush=True)
                if row['max_replay_db'] > .01:
                    raise ValueError('q2 复现超出 0.01 dB，请核对相机和收包')
            write(tag, row)
            del rx, packet
        rows.append(row)
    report = dict(scene=name, tier=tier, gaussians=n, fields=fields, uses=sum(fields.values()),
                  cbr_accounted=sum(fields.values())/(59*n), draws=[r['draw'] for r in rows],
                  timings=options, retries=trace, encode_seconds=encode, elapsed=clock()-start,
                  peak_mib=torch.cuda.max_memory_allocated()//2**20)
    write(folder/'complete.json', report)
    print('complete', name, 'seconds', round(report['elapsed'], 2), 'peak MiB', report['peak_mib'], flush=True)


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.raw_run
    ref = read(root/'plan.json')
    old = read(Path(ref['allocation_run'])/'plan.json')
    names = old['train']+old['heldout']
    if (not set(args.scenes).issubset(names) or len(set(args.scenes)) != len(args.scenes)
            or args.blocks < 16 or args.blocks % 16 or ref['split'] != 'test' or ref['snr_db'] != 10.
            or args.detail_nodes < 32 or args.detail_nodes % 32):
        raise ValueError('场景、测试条件或执行分片有误')
    legacy, records, bundle, _, protection = endpoint(args, active=tuple(names))
    if (legacy['identity'] != old['geometry'] or protection != old['protection']
            or bundle[2].attribute_batch != ref['noise_batch'] or ref['trials'] != old['trials']):
        raise ValueError('坐标、G2、后训方向或噪声分批与参考交付不一致')
    bundle[0].detail_nodes = args.detail_nodes
    base = load(args.protected_run/'base'/'layer_03.pt')
    state = {k: base[k] for k in ('loss_scales', 'plan')}
    del base
    manifest = dict(version='uniform_g2_attribute_resources_v2', tier=args.tier, protection=protection,
                    geometry=old['geometry'], raw_run=str(root), source=ref['input_sha256'], cost=ref['cost'],
                    noise_batch=ref['noise_batch'], trials=ref['trials'], snr=10., split='test',
                    scope='offline diagnostics, uniform original PLY; masks and swaps are not new deliveries',
                    finite='exact XYZ16 and block gains, zero channel noise, SNR input 10 dB',
                    awgn='actual received JSCC coordinates and gains, protected noisy attribute waveform',
                    gradients='current encoder only, fixed received gains and XYZ; latent + group auxiliary terms',
                    axes='two real directions fitted on finite, matched whole-scene clean transmit energy, fixed across draws')
    args.out.mkdir(exist_ok=args.resume, parents=True)
    if (args.out/'plan.json').exists() and read(args.out/'plan.json') != manifest:
        raise ValueError('恢复计划不符')
    write(args.out/'plan.json', manifest)
    for name in args.scenes:
        if (args.out/name/'complete.json').exists():
            continue
        rec = read(args.digital_run/'results'/name/'input.json')
        if rec['source_sha256'] != manifest['source'][name]:
            raise ValueError('原始 PLY 与对照不符')
        scene = raw_source(name, rec, records[name], args.root, old['entries'][name])
        inspect_scene(args, scene, bundle, state, manifest)
        del scene
        gc.collect()
        torch.cuda.empty_cache()
    print('finished', args.scenes, flush=True)


if __name__ == '__main__':
    with stable_rasterization():
        run(exchange.large.arguments(configure=configure))
