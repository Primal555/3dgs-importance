"""Paired q3 noiseless render check using attributes from the clean semantic output."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from statistics import fmean, median

import torch

from gaussian_jscc.cli import seed_all
from gaussian_jscc.modular_experiment import json_write
from gaussian_jscc.progressive_attribute_evaluation import decode_cached, layout_for
from gaussian_jscc.progressive_attribute_experiment import cache_scene
from gaussian_jscc.progressive_attribute_joint import read_endpoint
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.progressive_attribute_snr_check import endpoint_scene, load_endpoint
from gaussian_jscc.render_objective import image_distortion, image_metrics
from gaussian_jscc.rendering import render


def build_variants(finite, clean, degree):
    if (degree < 1 or finite.shape != clean.shape or finite.ndim != 2 or
            finite.shape[1] != 11 + 3 * (degree + 1) ** 2):
        raise ValueError('expected two aligned raw Gaussian tensors with higher-order SH')
    if not torch.equal(finite[:, :3], clean[:, :3]):
        raise ValueError('q3 and semantic receivers differ in XYZ or row order')
    if not torch.isfinite(finite).all() or not torch.isfinite(clean).all():
        raise ValueError('nonfinite Gaussian attributes')
    # Raw PLY order: xyz, opacity, log-scales, quaternion, RGB DC, higher-order SH.
    shape = finite.clone()
    shape[:, 4:11] = clean[:, 4:11]
    high_sh = finite.clone()
    high_sh[:, 14:] = clean[:, 14:]
    both = shape.clone()
    both[:, 14:] = clean[:, 14:]
    return dict(q3=finite, shape=shape, high_sh=high_sh, shape_and_high_sh=both, semantic=clean)


def render_views(variants, scene):
    rows = {name: [] for name in variants}
    for camera in scene.test_cameras:
        args = (camera, scene.degree, scene.white_background)
        semantic = render(variants['semantic'], *args)
        photo = camera.original_image[:3].to(semantic)
        source = scene.reference.get(camera, semantic.device)
        for name, raw in variants.items():
            image = semantic if name == 'semantic' else render(raw, *args)
            photo_metrics = image_metrics(image, photo)
            rows[name].append(dict(view=str(camera.image_name), photo_psnr=photo_metrics['psnr'],
                                   photo_mse=photo_metrics['mse'], source_psnr=image_metrics(image, source)['psnr'],
                                   semantic_render_mse=float(image_distortion(image, semantic))))
    return rows


def check_archived_views(measured, archived):
    previous = archived['views']
    if [v['view'] for v in measured] != [v['view'] for v in previous]:
        raise ValueError('test views differ from the archived endpoint')
    largest = max(abs(a[key] - b[key]) for a, b in zip(measured, previous)
                  for key in ('photo_psnr', 'source_psnr'))
    if largest > 1e-3:
        raise ValueError(f'per-view PSNR differs from the archived endpoint by {largest:.6f} dB')
    return largest


def summarize(rows):
    summaries = {}
    for name, results in rows.items():
        for row, baseline in zip(results, rows['q3']):
            row['photo_gain_vs_q3_db'] = row['photo_psnr'] - baseline['photo_psnr']
        gains = [r['photo_gain_vs_q3_db'] for r in results]
        fields = ('photo_psnr', 'photo_mse', 'source_psnr', 'semantic_render_mse', 'photo_gain_vs_q3_db')
        summary = {k: fmean(r[k] for r in results) for k in fields}
        summary.update(median_photo_gain_db=median(gains), improved_views=sum(g > 0 for g in gains))
        summaries[name] = summary
    return summaries


@torch.inference_mode()
def run_probe(run, out, scene_name):
    run, out = run.resolve(), out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('use a separate directory for the probe')
    model, plan, settings, identity = load_endpoint(run)
    spec = next((s for s in plan['selected_scenes'] if s['name'] == scene_name), None)
    if spec is None:
        raise ValueError(f'scene missing from endpoint: {scene_name}')
    record = plan['scene_records'][scene_name]
    archived_clean, archive = read_endpoint(run, scene_name, identity, settings, record)
    archived_q3 = archive[3, 'finite_noiseless', 0]
    condition = archived_q3.get('condition_snr_db', archived_q3['snr_db'])
    seed_all(settings.seed)
    torch.set_num_threads(settings.cpu_threads)
    device = torch.device('cuda')
    model.to(device).eval().requires_grad_(False)
    out.mkdir(parents=True, exist_ok=False)
    scene = endpoint_scene(spec, plan, model, out)
    cached = cache_scene(model, scene)['batches']
    seed = archived_q3['seed']
    clean, _ = decode_cached(model, scene, cached, layout_for(scene, 1, settings.seed),
                             settings.snr, seed, clean=True)
    with tempfile.TemporaryDirectory(prefix='q3-packet-', dir=out) as temp:
        packet = Path(temp) / 'sender'
        layouts = layout_for(scene, 3, settings.seed)
        measured, cost = export_packet(model, scene, cached, layouts, settings.snr, seed, packet,
                                       noiseless=True, condition_snr=condition)
        if measured != archived_q3['packet_measured'] or cost != archived_q3['accounting']:
            raise ValueError('q3 packet differs from the archived communication ledger')
        finite = receive_packet(model, packet)
    del cached
    variants = build_variants(finite.to(device), clean.to(device), scene.degree)
    print(f'{scene_name}: rendering {len(variants)} outputs on {len(scene.test_cameras)} test views', flush=True)
    rows = render_views(variants, scene)
    max_error = {name: check_archived_views(rows[name], original)
                 for name, original in [('q3', archived_q3), ('semantic', archived_clean)]}
    summary = summarize(rows)
    report = dict(scene=scene_name, source_run=str(run), step=plan['total_updates'], codec_id=identity,
                  probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scene_fingerprint=scene.fingerprint, scope='archived test cameras', views=len(scene.test_cameras),
                  gaussians=len(finite), symbols_per_gaussian=model.layer_config.rates[3],
                  path='finite_noiseless', condition_snr_db=condition, seed=seed, packet_measured=measured,
                  q3_accounting=cost, max_archived_psnr_error_db=max_error,
                  replacement='Clean decoded attributes on the same q3 rows and XYZ. Shape replaces log-scales '
                              'and quaternion. High SH replaces all non-DC coefficients. Hybrid renders are '
                              'offline diagnostics; only q3 represents a finite-symbol delivery.',
                  summary=summary, per_view=rows)
    json_write(out/'attribute_swaps.json', report)
    for name, entry in summary.items():
        print(f"{name}: photo {entry['photo_psnr']:.5f} dB, gain {entry['photo_gain_vs_q3_db']:+.5f} dB",
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--scene', default='truck')
    args = parser.parse_args()
    run_probe(args.run, args.out, args.scene)
