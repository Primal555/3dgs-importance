"""Pair archived q1 deliveries and measure the visible error from shape alone on the same test views."""
import argparse
import gc
import json
import tempfile
from pathlib import Path
from statistics import fmean

import torch

from gaussian_jscc.modular_experiment import json_write
from gaussian_jscc.progressive_attribute_evaluation import decode_cached, layout_for
from gaussian_jscc.progressive_attribute_experiment import cache_scene
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.progressive_attribute_snr_check import endpoint_scene, load_endpoint
from gaussian_jscc.progressive_receiver_trials import paired_results
from gaussian_jscc.progressive_shape_supervision import shape_scene
from gaussian_jscc.render_objective import image_distortion
from gaussian_jscc.rendering import RenderReference, render


def photo_psnr(image, photo):
    return float(-10 * image_distortion(image, photo[:3].to(image)).clamp_min(1e-12).log10())


@torch.no_grad()
def measure_shape(model, scene, cached, layouts, clean, archived, work):
    with tempfile.TemporaryDirectory(dir=work, prefix='q1-packet-') as name:
        packet = Path(name)/'sender'
        measured, ledger = export_packet(model, scene, cached, layouts, archived['snr_db'], archived['seed'],
                                         packet, noiseless=archived['path'] == 'finite_noiseless')
        if measured != archived['packet_measured'] or ledger != archived['accounting']:
            raise ValueError('reconstructed packet differs from the archived bill')
        raw = receive_packet(model, packet)
    if not torch.equal(raw[:, :3], clean.raw[:, :3]):
        raise ValueError('q1 and clean semantic point order or delivered XYZ differ')
    first = scene.test_cameras[0]
    device = next(model.parameters()).device
    image = render(raw.to(device), first, scene.degree, scene.white_background)
    error = abs(photo_psnr(image, first.original_image)-archived['views'][0]['photo_psnr'])
    if str(first.image_name) != archived['views'][0]['view'] or error > 1e-3:
        raise ValueError(f'normal packet photo replay differs by {error:.6f} dB')
    hybrid = shape_scene(raw, clean.raw).to(device)
    values = [float(image_distortion(render(hybrid, c, scene.degree, scene.white_background), clean.get(c, device)))
              for c in scene.test_cameras]
    return dict(seed=archived['seed'], trial=archived['trial'], mse=fmean(values), per_view_mse=values,
                normal_packet_replay_error_db=error)


@torch.no_grad()
def compare(control, trial, out):
    baseline, old, settings, old_id = load_endpoint(control)
    model, plan, _, new_id = load_endpoint(trial)
    if ('q1_shape_supervision' not in plan or 'q1_shape_supervision' in old or
            old['schedule'][:2] != plan['schedule'] or any(old[k] != plan[k] for k in
            ('semantic_slot', 'channel', 'settings', 'scene_records', 'local_response', 'cost_protocol'))):
        raise ValueError('expected matched scratch q1 runs using the same semantic model, scenes, settings and budget')
    early = torch.load(control/'checkpoints/layer_01.pt', map_location='cpu', weights_only=True)['state']
    for k, v in baseline.state_dict().items():
        if k.startswith(('semantic.', 'encoders.0.', 'decoders.0.', 'q1_receiver.')) or k == 'neighbor_enabled':
            if not torch.equal(v, early[k]):
                raise ValueError('historical q1 changed after its channel stage: '+k)
    del early
    baseline.cuda().eval().requires_grad_(False)
    model.cuda().eval().requires_grad_(False)
    torch.set_num_threads(settings.cpu_threads)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(control_id=old_id, trial_id=new_id, control=str(control), trial=str(trial),
        diagnostic='shape-only image MSE with reliable side files against the clean semantic scene; normal deliveries are in quality',
        scenes={})
    summary = out/'paired.json'
    if summary.exists():
        existing = json.loads(summary.read_text(encoding='utf8'))
        if any(existing.get(k) != v for k, v in report.items() if k != 'scenes'):
            raise ValueError('output belongs to another pair of runs')
        report = existing
    for spec in plan['selected_scenes']:
        n = spec['name']
        if n in report['scenes']:
            continue
        scene = endpoint_scene(spec, plan, model, out)
        cached = cache_scene(model, scene)['batches']
        layouts = layout_for(scene, 1, settings.seed)
        names = [str(c.image_name) for c in scene.test_cameras]
        archives = [json.loads((d/'evaluation/final'/n/'summary.json').read_text(encoding='utf8')) for d in (control, trial)]
        quality = paired_results(archives[1]['rows'], archives[0], dict(tier=1, control_codec_id=old_id,
                                 evaluation=dict(trials=settings.trials)), n, names)
        rows = [[r for r in a['rows'] if r['layer'] == 1] for a in archives]
        if any(r['codec_id'] != new_id for r in rows[1]):
            raise ValueError('archived trial model identity mismatch')
        for r in rows[0] + rows[1]:
            if r['path'] == 'awgn':
                link = r['actual_delivery']
                if link['total_channel_uses'] != r['accounting']['total_channel_uses']:
                    raise ValueError('actual and serialized packet costs differ')
                if link['status'] == 'success' and (set(link['streams']) != {'xyz.bin', 'metadata.bin', 'scales.bin'}
                        or any(s['crc_error_blocks'] or s['source_sha256'] != s['received_sha256']
                               for s in link['streams'].values())):
                    raise ValueError('delivered side files failed their integrity checks')
        raw, _ = decode_cached(model, scene, cached, layouts, settings.snr, settings.seed+1000, clean=True)
        clean = RenderReference(raw, scene.degree, scene.white_background)
        original = fmean(photo_psnr(scene.reference.get(c, 'cuda'), c.original_image) for c in scene.test_cameras)
        shapes = {}
        for path in ('finite_noiseless', 'awgn'):
            arms = {}
            for label, codec, results in zip(('control', 'trial'), (baseline, model), rows):
                samples = [measure_shape(codec, scene, cached, layouts, clean, r, out) for r in results if r['path'] == path]
                arms[label] = dict(mean_mse=fmean(v['mse'] for v in samples), draws=samples)
            shapes[path] = arms
        report['scenes'][n] = dict(views=names, original_photo_psnr=original, semantic_photo_psnr=archives[1]['clean']['photo_psnr'],
                                  quality=quality, shape_render=shapes)
        json_write(summary, report)
        print(f'{n}: completed q1 test comparison', flush=True)
        del raw, clean, cached, scene
        gc.collect()
        torch.cuda.empty_cache()
    json_write(out/'complete.json', dict(control_id=old_id, trial_id=new_id, scenes=list(report['scenes'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('control', 'trial', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    compare(args.control.resolve(), args.trial.resolve(), args.out.resolve())
