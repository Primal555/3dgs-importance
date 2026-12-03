"""Deliver uniform q3 with sender-side shape refinement and the archived receiver."""
import argparse
import gc
import json
import tempfile
import time
from pathlib import Path

import torch

from .cli import seed_all
from .digital_side_delivery import sha
from .modular_experiment import json_write
from .progressive_attribute_evaluation import deliver_packet, layout_for, render_metrics
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_joint import read_endpoint
from .progressive_attribute_packet import export_packet, receive_packet
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .progressive_attribute_swap_check import check_archived_views
from .progressive_receiver_trials import paired_results
from .progressive_render_precoding import RenderShapePrecoding
from .progressive_shape_precoding import ShapePrecoding
from .successive_delivery_packet import SIDE_FILES


@torch.no_grad()
def measure(model, scene, cached, layouts, settings, archived, out, refiner, *, actual):
    finite = archived['path'] == 'finite_noiseless'
    with tempfile.TemporaryDirectory(prefix='packet-', dir=out) as temp:
        folder = Path(temp)
        sender = folder/'sender'
        torch.cuda.synchronize()
        start = time.perf_counter()
        measured, cost = export_packet(model, scene, cached, layouts, settings.snr, archived['seed'], sender,
                                       noiseless=finite, refine_symbols=refiner)
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - start
        if measured != archived['packet_measured'] or cost != archived['accounting']:
            raise ValueError('q3 packet size or billed uses differ from the baseline')
        hashes = {name: sha(sender/name) for name in SIDE_FILES}
        if not finite:
            for name in SIDE_FILES:
                if hashes[name] != archived['actual_delivery']['streams'][name]['source_sha256']:
                    raise ValueError(f'q3 side bytes changed: {name}')
        raw = receive_packet(model, sender)
        metrics = render_metrics(raw, model, scene, scene.test_cameras, None)
        row = dict(scene=scene.name, scope='test', layer=3, codec_id=archived['codec_id'], path=archived['path'],
                   trial=archived['trial'], seed=archived['seed'], snr_db=settings.snr, packet_measured=measured,
                   accounting=cost, side_sha256=hashes, encode_seconds=encode_seconds, **metrics)
        if not finite and actual:
            torch.cuda.empty_cache()
            row['actual_delivery'] = deliver_packet(model, sender, folder/'receiver', folder, raw, cost,
                                                    metrics, settings, archived['trial'])
    return row


def evaluate_scene(run, out, model, plan, settings, identity, spec, config):
    out.mkdir(parents=True, exist_ok=True)
    name = spec['name']
    clean, archive = read_endpoint(run, name, identity, settings, plan['scene_records'][name])
    scene = endpoint_scene(spec, plan, model, out)
    cached = cache_scene(model, scene)['batches']
    layouts = layout_for(scene, 3, settings.seed)
    use_render = config.get('objective') == 'render'
    if use_render:
        refiner = RenderShapePrecoding(model, scene, cached, layouts, settings.snr, settings.seed+1000,
                                      **config['solver'])
    else:
        refiner = ShapePrecoding(model, scene.geometry, **config['solver'])
    rows = []
    for path, count in [('finite_noiseless', 1), ('awgn', settings.trials)]:
        for trial in range(count):
            old = archive[3, path, trial]
            row_file = out/f'{path}_{trial}.json'
            if row_file.exists():
                row = json.loads(row_file.read_text(encoding='utf8'))
            else:
                if trial == 0:
                    control = measure(model, scene, cached, layouts, settings, old, out, None, actual=False)
                    parity = check_archived_views(control['views'], old)
                preparation = 0.
                if use_render and refiner.guidance is None:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    refiner.prepare()
                    torch.cuda.synchronize()
                    preparation = time.perf_counter() - start
                row = measure(model, scene, cached, layouts, settings, old, out, refiner, actual=True)
                row['encode_seconds'] += preparation
                if trial == 0:
                    if control['side_sha256'] != row['side_sha256']:
                        raise ValueError('original and refined packets have different side files')
                    row['control_encode_seconds'] = control['encode_seconds']
                    row['max_control_render_difference_db'] = parity
                if path == 'finite_noiseless':
                    if use_render:
                        row['render_guidance'] = refiner.guidance
                    stats = refiner.statistics
                    points = sum(s['points'] for s in stats)
                    if points != len(scene.raw):
                        raise ValueError('missing q3 sender blocks')
                    row['sender'] = dict(points=points, blocks=sum(s['blocks'] for s in stats),
                        shape_mse_before=sum(s['shape_before_sum'] for s in stats)/points,
                        shape_mse_after=sum(s['shape_after_sum'] for s in stats)/points,
                        max_relative_displacement=max(s['max_relative_displacement'] for s in stats),
                        max_relative_energy_error=max(s['max_relative_energy_error'] for s in stats))
                json_write(row_file, row)
            rows.append(row)
            print(f"{name} {path} {trial}: photo {row['photo_psnr']:.5f} dB, "
                  f"change {row['photo_psnr']-old['photo_psnr']:+.5f} dB", flush=True)
    names = [str(c.image_name) for c in scene.test_cameras]
    paired = paired_results(rows, dict(rows=list(archive.values())), config, name, names)
    finite_row = rows[0]
    paired.update(clean_photo_psnr=clean['photo_psnr'], sender=finite_row['sender'],
                  original_encode_seconds=finite_row['control_encode_seconds'],
                  refined_encode_seconds=finite_row['encode_seconds'],
                  control_max_view_error_db={r['path']: r['max_control_render_difference_db']
                                             for r in rows if r['trial'] == 0})
    if use_render:
        paired['render_guidance'] = finite_row['render_guidance']
    json_write(out/'paired.json', paired)


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('use a separate experiment directory')
    model, plan, settings, identity = load_endpoint(run)
    eligible = [s for s in plan['selected_scenes'] if args.objective != 'render' or s['role'] == 'train']
    names = args.scenes or [s['name'] for s in eligible]
    specs = [s for s in eligible if s['name'] in names]
    if {s['name'] for s in specs} != set(names):
        if args.objective == 'render':
            raise ValueError('render-guided encoding requires scenes with disjoint calibration poses')
        raise ValueError('unknown scene for this endpoint')
    config = dict(version='q3_clean_shape_precoding_v1', source_run=str(run), step=plan['total_updates'],
                  control_codec_id=identity, tier=3, scenes=[s['name'] for s in specs], evaluation=vars(settings),
                  solver=dict(steps=4, angle=.04, blocks_per_solve=args.blocks_per_solve),
                  target='current clean semantic log covariance; keep q3 opacity, DC and higher SH near baseline',
                  constraints='unchanged prefix, receiver and side files; equal increment energy per original block',
                  selection='per-block sender loss only; no cameras, photos or delivery noise available to solver')
    if args.objective == 'render':
        config.update(version='q3_render_shape_precoding_v2', objective='render',
                      target='RGB render with clean semantic scales and rotation and other baseline q3 attributes',
                      selection='backtrack on 32 spaced training poses; accept lower calibration RGB MSE, no photos or delivery noise')
    plan_path = out/'plan.json'
    if out.exists():
        if not plan_path.is_file() or json.loads(plan_path.read_text(encoding='utf8')) != config:
            raise ValueError('output belongs to a different experiment')
    else:
        out.mkdir(parents=True)
        json_write(plan_path, config)
    if args.gpu_memory_gib:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., args.gpu_memory_gib * 2**30 / total))
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    model.cuda().eval().requires_grad_(False)
    for spec in specs:
        scene_out = out/spec['name']
        if not (scene_out/'paired.json').exists():
            evaluate_scene(run, scene_out, model, plan, settings, identity, spec, config)
            gc.collect()
            torch.cuda.empty_cache()
    if model.identity() != identity:
        raise ValueError('frozen codec changed')
    json_write(out/'complete.json', dict(status='complete', codec_id=identity, scenes=config['scenes']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--objective', choices=('attributes', 'render'), default='attributes')
    parser.add_argument('--blocks-per-solve', type=int, default=8)
    parser.add_argument('--gpu-memory-gib', type=float, default=7.)
    main(parser.parse_args())
