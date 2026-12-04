"""Paired SNR diagnostics for a completed private128 channel or alternating run."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from .cli import device_for, seed_all
from .data import read_ply
from .modular_config import ModularCodecConfig
from .modular_experiment import json_write
from .perceptual_metrics import LPIPSEvaluator
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec
from .progressive_attribute_evaluation import assess
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_joint import LAYOUTS, read_endpoint
from .semantic_attribute_codec import SemanticAttributeCodec
from .successive_multiscene_inputs import make_scene


def summarize(rows):
    summary = []
    for layout in LAYOUTS:
        for path in ('finite_noiseless', 'awgn'):
            subset = [r for r in rows if r['layer'] == layout and r['path'] == path]
            if not subset:
                continue
            entry = dict(layout=layout, path=path, reliable_side_photo_psnr=fmean(r['photo_psnr'] for r in subset),
                         mean_channel_uses=fmean(r['accounting']['total_channel_uses'] for r in subset))
            delivered = [r['actual_delivery'] for r in subset if 'actual_delivery' in r]
            if delivered:
                successes = [d['metrics']['photo_psnr'] for d in delivered if d['status'] == 'success']
                entry.update(attempts=len(delivered), successes=len(successes),
                             delivered_photo_psnr=fmean(successes) if successes else None)
            summary.append(entry)
    return summary


def load_endpoint(run):
    saved = torch.load(run/'checkpoints/final.pt', map_location='cpu', weights_only=True)
    plan, slot = saved['plan'], saved['plan']['semantic_slot']
    settings = argparse.Namespace(**(plan.get('evaluation') or plan['settings']))
    base = settings.snr
    complete = json.loads((run/'complete.json').read_text(encoding='utf8'))
    model = LayeredAttributeCodec(SemanticAttributeCodec(slot['arm'], ModularCodecConfig.from_dict(slot['config'])),
                                  LayerConfig(**plan['channel']))
    model.load_state_dict(saved['state'])
    identity = model.identity()
    if (complete['status'] != 'complete' or identity != complete['codec_id'] or base != 10
            or tuple(model.layer_config.rates) != (0, 8, 24, 48)):
        raise ValueError('expected a completed 10 dB three-tier endpoint')
    return model, plan, settings, identity


def endpoint_scene(scene_spec, plan, model, out, *, stream_images=False):
    old = plan['scene_records'][scene_spec['name']]
    scene_args = argparse.Namespace(**old, validation_views=len(old['validation_view_names']),
                                    test_views=len(old['test_view_names']), net_bits_per_use=2.,
                                    stream_camera_images=stream_images)
    return make_scene(scene_spec, *read_ply(scene_spec['ply']), model, scene_args, out, old=old)


def main(run, out, device_name):
    run, out = run.resolve(), out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('SNR diagnostic output must be separate from the source run')
    model, plan, settings, identity = load_endpoint(run)
    base = settings.snr
    spec = dict(source_run=str(run), codec_id=identity, physical_snr=[5, 10, 15], seed=settings.seed,
                trials=settings.trials, reference_condition_db=base, archived_endpoint='evaluation/final')
    if out.exists() and json.loads((out/'plan.json').read_text(encoding='utf8')) != spec:
        raise ValueError('existing SNR diagnostic uses another endpoint')
    json_write(out/'plan.json', spec)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    device = device_for(device_name)
    model.to(device).eval().requires_grad_(False)
    perceptual = LPIPSEvaluator(device) if settings.lpips else None
    settings.record_symbol_diagnostics = False
    settings.grouped_attribute_supervision = False
    for scene_spec in plan['selected_scenes']:
        name = scene_spec['name']
        old = plan['scene_records'][name]
        settings.snr = base
        clean, archive = read_endpoint(run, name, identity, settings, old)
        result = dict(clean_photo_psnr=clean['photo_psnr'], conditions={'10_at_10': summarize(archive.values())})
        scene = endpoint_scene(scene_spec, plan, model, out)
        cached = cache_scene(model, scene)['batches']
        for physical in (5, 15):
            settings.snr = physical
            for condition in (base, physical):
                label = f'{condition:g}_at_{physical}'
                print(f'{name}: network {condition:g} dB, physical {physical} dB', flush=True)
                matched = condition == physical
                rows = assess(model, scene, cached, settings, out/name/label, scope='test', layers=LAYOUTS,
                              perceptual=perceptual, condition_snr=condition, actual=matched,
                              paths=('finite_noiseless', 'awgn') if matched else ('awgn',))
                result['conditions'][label] = summarize(rows)
                json_write(out/name/'matrix.json', result)
        del scene, cached
    json_write(out/'complete.json', dict(status='complete', codec_id=identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    main(args.run, args.out, args.device)
