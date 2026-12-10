"""Paired rate–distortion evaluation of an independent Gaussian-center link."""

import argparse
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
from statistics import fmean
import tempfile

import numpy as np
from plyfile import PlyData
import torch

from comparison_baselines.digital_link import file_channel_cost
from .attribute_context_layout import masked_batch, scene_layout
from .data import prepare
from .geometry_jscc import GROUP, GeometryResidualCodec, frame, grouped, make_delivery, transmit
from .modular_config import ModularCodecConfig
from .modular_experiment import json_write
from .position_delivery import MORTON_XYZ
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, state_digest
from .progressive_attribute_evaluation import deliver_packet, layout_for, render_metrics
from .progressive_attribute_packet import export_packet, receive_packet
from .progressive_attribute_snr_check import endpoint_scene
from .render_objective import spaced_indices
from .semantic_attribute_codec import SemanticAttributeCodec


ARMS = ((13, 1), (14, 1), (13, 2))
FIELDS = ('source_psnr', 'photo_psnr')
LAYOUTS = ('q2', 'mixed_q2')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def training_grid(spec):
    vertices = PlyData.read(spec['ply'])['vertex'].data
    xyz = torch.from_numpy(np.stack([vertices[axis] for axis in ('x', 'y', 'z')], axis=1))
    ordered, geometry, _ = prepare(xyz, 16)
    grid = geometry.quantize(ordered).to(torch.int32)
    live = grouped(torch.ones(len(grid), 1, dtype=torch.bool)).squeeze(-1)
    return grouped(grid), live, geometry.span


def fit_arm(b, k, data, out, args):
    path = out / f'b{b}_k{k}.pt'
    torch.manual_seed(args.seed)
    net = GeometryResidualCodec(k).to(args.device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    start = 0
    if path.is_file():
        state = torch.load(path, map_location=args.device, weights_only=True)
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start = state['step']
    width = 1 << (16 - b)
    for step in range(start, args.steps):
        scene = step % len(data)
        visit = step // len(data)
        g = torch.Generator().manual_seed(args.seed + 17 * step)
        noise = torch.Generator(device=args.device).manual_seed(args.seed + 900000 + step)
        grid, active, span = data[scene]
        ids = torch.randint(len(grid), (256,), generator=g)
        x = grid[ids].to(args.device)
        live = active[ids]
        if visit % 4 in (1, 3):
            live = live & (torch.rand(live.shape, generator=g) >= 0.18)
        live = live.to(args.device)
        coarse = ((x >> (16 - b)) * width).float() + (width - 1) * 0.5
        target = ((x - coarse) / ((width - 1) * 0.5)).masked_fill(~live[..., None], 0.0)
        context = coarse / width
        z = net.encode(target, context, live)
        y = transmit(z, 10.0, noise, noiseless=visit % 4 in (1, 2))
        pred = net.decode(y, context, live)
        # A grid step in each axis spans a different physical distance.
        weights = (span / span.square().mean().sqrt()).to(args.device)
        loss = ((pred - target) * weights).square()[live].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 300 == 0 or step + 1 == args.steps:
            tmp = path.with_suffix('.tmp')
            torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), step=step + 1), tmp)
            tmp.replace(path)
            print(f'b{b} k{k} {step+1}/{args.steps} loss={float(loss):.6f}', flush=True)
    return net.eval().requires_grad_(False)


def coordinate_uses(data):
    return file_channel_cost(len(data))['total_channel_uses']


def geometry_formats(grid, q, ids):
    fixed = {b: frame(grid, q, b) for b in (12, 13, 14, 15, 16)}
    formats = {f'd{b}': packet for b, packet in fixed.items()}
    n = int((q > 0).sum())
    for (b, k), digest in ids.items():
        name = f'b{b}_k{k}'
        data = frame(grid, q, b, symbols=k, model_id=digest)
        formats[name] = data
        budget = coordinate_uses(data) + k * n
        lower = max(bit for bit, pkt in fixed.items() if coordinate_uses(pkt) <= budget)
        best = fixed[lower]
        if lower < 16:
            lo, hi = 1, 4095
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = frame(grid, q, lower, promoted=mid)
                cost = coordinate_uses(candidate)
                if cost <= budget:
                    if cost >= coordinate_uses(best):
                        best = candidate
                    lo = mid + 1
                else:
                    hi = mid - 1
        formats['matched_' + name] = best
    return formats


def cached_inputs(model, scene, layouts):
    model.set_scene_geometry(scene.geometry)
    # A changed q0 mask changes the frozen semantic encoder's input context.
    return [masked_batch(model, features, q) for features, q in zip(scene.groups, layouts)]


@torch.no_grad()
def measure(
    model, scene, cached, layouts, grid, q, data, models, cameras, args, trial, finite, folder, physical
):
    attr_seed = args.seed + 1000 + trial
    geo_seed = args.seed + 90000 + trial
    delivery = make_delivery(data, grid, q, models, 10.0, geo_seed, finite)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        sender = Path(tmp) / 'sender'
        # The baseline takes the unmodified production export/receive path.
        custom = None if data.startswith(b'XZ16') else delivery
        measured, cost = export_packet(
            model, scene, cached, layouts, 10.0, attr_seed, sender, noiseless=finite, geometry_delivery=custom
        )
        if (sender / 'xyz.bin').read_bytes() != data:
            raise ValueError('experiment and production XYZ byte streams differ')
        raw = receive_packet(model, sender, geometry_models=models)
        metrics = render_metrics(raw, model, scene, cameras, None)
        live = q > 0
        error = (raw[:, :3].double() - scene.raw[live, :3].double()).norm(dim=-1)
        geom_symbols = len(delivery.received)
        attr_symbols = int(torch.tensor(model.layer_config.rates)[q].sum())
        if measured['payload_complex_symbols'] != attr_symbols + geom_symbols:
            raise ValueError('incorrect geometry/attribute channel-use ledger')
        row = dict(
            trial=trial,
            finite=finite,
            attribute_seed=attr_seed,
            geometry_seed=geo_seed,
            points=int(live.sum()),
            geometry_complex_symbols=geom_symbols,
            attribute_complex_symbols=attr_symbols,
            geometry_uses=geom_symbols + cost['streams']['coordinates']['total_channel_uses'],
            total_uses=cost['total_channel_uses'],
            packet_measured=measured,
            accounting=cost,
            world_rmse=float(error.square().mean().sqrt()),
            world_p95=float(torch.quantile(error, 0.95)),
            **metrics,
        )
        if physical:
            row['delivery'] = deliver_packet(
                model,
                sender,
                Path(tmp) / 'receiver',
                folder,
                raw,
                cost,
                metrics,
                args,
                trial,
                geometry_models=models,
            )
        return row


def evaluate(model, source, specs, names, models, ids, args, *, scope, arms=None):
    out = args.out / scope
    for name in names:
        scene = endpoint_scene(specs[name], source, model, out, stream_images=True)
        if scene.raw.device.type != 'cpu' or model.cfg.block_size != 256:
            raise ValueError('expected CPU Morton rows in the original 256-point blocks')
        cams = scene.val_cameras if scope == 'validation' else scene.test_cameras
        if scope == 'validation':
            cams = [cams[i] for i in spaced_indices(len(cams), min(args.views, len(cams)))]
        else:
            # Cache each source image on CPU before the reconstructed scene occupies GPU memory.
            for camera in cams:
                scene.reference.get(camera, args.device)
        for layout in LAYOUTS:
            lays = (
                layout_for(scene, 2, args.seed)
                if layout == 'q2'
                else scene_layout(scene, 2, args.seed + 700001)
            )
            q = torch.cat([tier[original >= 0] for tier, original in zip(lays, scene.group_ids)])
            cached = cached_inputs(model, scene, lays)
            # Mirror the production exporter, including receiver-device float32 rounding.
            units = torch.cat([f[..., :3][idx >= 0] for f, idx in zip(scene.groups, scene.group_ids)])
            grid = (units.to(args.device).clamp(0, 1) * 65535).round().int().cpu().numpy()
            formats = geometry_formats(grid, q, ids)
            selected = arms or list(formats)
            for arm in selected:
                for finite, trial_count in ((True, 1), (False, args.trials if scope == 'test' else 2)):
                    for trial in range(trial_count):
                        folder = out / name / layout / arm / ('finite' if finite else 'awgn') / str(trial)
                        if (folder / 'result.json').exists():
                            continue
                        folder.mkdir(parents=True, exist_ok=True)
                        row = measure(
                            model,
                            scene,
                            cached,
                            lays,
                            grid,
                            q,
                            formats[arm],
                            models,
                            cams,
                            args,
                            trial,
                            finite,
                            folder,
                            physical=scope == 'test' and not finite,
                        )
                        json_write(folder / 'result.json', dict(scene=name, layout=layout, arm=arm, **row))
                        if trial == 0:
                            print(
                                f'{scope} {name} {layout} {arm} {"finite" if finite else "AWGN"} '
                                f'source={row["source_psnr"]:.3f} photo={row["photo_psnr"]:.3f} '
                                f'geometry={row["geometry_uses"]} total={row["total_uses"]}',
                                flush=True,
                            )
            del cached
        del scene
        gc.collect()
        torch.cuda.empty_cache()


def compare(out, scope):
    rows = [read(file) for file in (out / scope).glob('*/*/*/*/*/result.json')]
    by_key = {(r['scene'], r['layout'], r['arm'], r['finite'], r['trial']): r for r in rows}
    result = {}
    for arm in sorted({r['arm'] for r in rows}):
        cohorts = []
        for scene, layout, finite in sorted({(r['scene'], r['layout'], r['finite']) for r in rows}):
            subset = [
                r
                for r in rows
                if (r['scene'], r['layout'], r['finite'], r['arm']) == (scene, layout, finite, arm)
            ]
            pairs = [(r, by_key[scene, layout, 'd16', finite, r['trial']]) for r in subset]
            successful = [r for r in subset if r.get('delivery', {}).get('status', 'success') == 'success']
            delivered = [
                (r, s)
                for r, s in pairs
                if all(x.get('delivery', {}).get('status', 'success') == 'success' for x in (r, s))
            ]
            deltas = {
                field: fmean(r[field] - s[field] for r, s in delivered) if delivered else None
                for field in FIELDS
            }
            matched = (
                [(r, by_key[scene, layout, 'matched_' + arm, finite, r['trial']]) for r, _ in pairs]
                if arm.startswith('b')
                else []
            )
            ok = [
                (r, s)
                for r, s in matched
                if all(x.get('delivery', {}).get('status', 'success') == 'success' for x in (r, s))
            ]
            cohorts.append(
                dict(
                    scene=scene,
                    layout=layout,
                    finite=finite,
                    attempts=len(pairs),
                    paired_successes=len(delivered),
                    successes=len(successful),
                    success_rate=len(successful) / len(subset),
                    physical_side_delivery=all('delivery' in r for r in subset),
                    psnr_given_success={
                        field: fmean(r[field] for r in successful) if successful else None for field in FIELDS
                    },
                    total_billed_channel_uses=sum(r['total_uses'] for r in subset),
                    mean_total_uses=fmean(r['total_uses'] for r, _ in pairs),
                    total_saved_fraction=fmean(1 - r['total_uses'] / s['total_uses'] for r, s in pairs),
                    geometry_saved_fraction=fmean(
                        1 - r['geometry_uses'] / s['geometry_uses'] for r, s in pairs
                    ),
                    matched_digital=(
                        {field: fmean(r[field] - s[field] for r, s in ok) if ok else None for field in FIELDS}
                        | dict(
                            paired_successes=len(ok),
                            extra_uses=fmean(r['total_uses'] - s['total_uses'] for r, s in matched),
                        )
                        if matched
                        else None
                    ),
                    **deltas,
                )
            )
        values = [r[field] for r in cohorts for field in FIELDS]
        result[arm] = dict(
            cohorts=cohorts,
            worst_delta=min(values) if all(x is not None for x in values) else None,
            mean_total_uses=fmean(r['mean_total_uses'] for r in cohorts),
        )
    return result


def choose(summary, names):
    eligible = [
        n
        for n in names
        if summary[n]['worst_delta'] is not None
        and summary[n]['worst_delta'] >= -0.1
        and (n == 'd16' or all(row['total_saved_fraction'] > 0 for row in summary[n]['cohorts']))
    ]
    if eligible:
        return min(eligible, key=lambda n: summary[n]['mean_total_uses']), True
    return max(names, key=lambda n: summary[n]['worst_delta']), False


def main(args):
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    source, progress = saved['plan'], saved['progress']
    if (
        not source.get('attribute_context')
        or source['settings']['snr'] != 10
        or progress['step'] < sum(p['steps'] for p in source['schedule'][:3])
    ):
        raise ValueError('expected a frozen neighborhood checkpoint with trained q1 and q2')
    if args.steps < 8 or args.steps % 8 or args.views < 1 or args.trials < 1:
        raise ValueError('use positive view/trial budgets and a multiple of eight training updates')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    specs = {s['name']: s for s in source['selected_scenes']}
    train = ('truck', 'playroom')
    if any(specs[n]['role'] != 'train' for n in train):
        raise ValueError('invalid geometry training scenes')
    plan = dict(
        version='geometry_jscc_pilot_v1',
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        checkpoint_step=progress['step'],
        settings={k: v for k, v in vars(args).items() if k not in ('out', 'checkpoint')},
        geometry_train=list(train),
        transfer='bonsai',
        arms=[list(a) for a in ARMS],
        layouts=list(LAYOUTS),
    )
    plan_file = args.out / 'plan.json'
    if plan_file.exists():
        recorded = read(plan_file)
        # The GPU allocator cap is an execution setting. Preserve the original launch record.
        recorded['settings']['memory_fraction'] = args.memory_fraction
        if recorded != plan:
            raise ValueError('output contains another geometry experiment')
    else:
        json_write(plan_file, plan)
    print(f'GPU allocator limit: {args.memory_fraction:.0%}', flush=True)
    data = [training_grid(specs[n]) for n in train]
    models, ids = {}, {}
    for b, k in ARMS:
        net = fit_arm(b, k, data, args.out, args)
        digest = state_digest(net.state_dict())
        models[digest] = net
        ids[b, k] = digest
    del data
    slot = source['semantic_slot']
    config = ModularCodecConfig.from_dict(slot['config'])
    model = LayeredAttributeCodec(
        SemanticAttributeCodec(slot['arm'], config), LayerConfig(**source['channel'])
    )
    model.load_state_dict(saved['state'])
    model.wire_position_cfg = replace(config, position_compression=MORTON_XYZ)
    del saved
    model.to(args.device).eval().requires_grad_(False)
    from .stable_raster import stable_rasterization

    with stable_rasterization(128 << 20):
        selection_file = args.out / 'selection.json'
        if selection_file.is_file():
            selection = read(selection_file)
            print(f'Resuming selected test arms: {selection["test_arms"]}', flush=True)
        else:
            evaluate(model, source, specs, train, models, ids, args, scope='validation')
            val = compare(args.out, 'validation')
            winner, passed = choose(val, [f'b{b}_k{k}' for b, k in ARMS])
            digital, _ = choose(val, [n for n in val if n.startswith(('d', 'matched_'))])
            arms = list(
                dict.fromkeys(['d16', winner, 'matched_' + winner, digital, 'd' + winner.split('_')[0][1:]])
            )
            selection = dict(validation=val, hybrid=winner, passed=passed, digital=digital, test_arms=arms)
            json_write(selection_file, selection)
        evaluate(model, source, specs, (*train, 'bonsai'), models, ids, args, scope='test', arms=selection['test_arms'])
    json_write(
        args.out / 'complete.json',
        dict(status='complete', selection=selection['hybrid'], validation_passed=selection['passed'],
             test=compare(args.out, 'test')),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--digital-python', required=True)
    parser.add_argument('--digital-device', default='cpu')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--memory-fraction', type=float, default=0.14)
    parser.add_argument('--steps', type=int, default=2400)
    parser.add_argument('--views', type=int, default=8)
    parser.add_argument('--trials', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.set_defaults(snr=10.0)
    main(parser.parse_args())
