"""Paired photo-supervision transfer diagnostic at a shared alternating checkpoint."""
import argparse
from pathlib import Path
import json
from statistics import fmean

import torch

from .cli import device_for, seed_all
from .modular_config import ModularCodecConfig
from .modular_experiment import json_write
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec
from .progressive_attribute_evaluation import assess
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_snr_check import endpoint_scene
from .semantic_attribute_codec import SemanticAttributeCodec


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def stage(run, label):
    saved = torch.load(run/'checkpoints'/f'{label}_end.pt', weights_only=True, map_location='cpu')
    plan, step = saved['plan'], saved['progress']['step']
    if (saved['family'] != 'progressive_attribute_alternating_v1' or
            not any(p['name'] == label and p['end_step'] == step for p in plan['alternating_schedule'])):
        raise ValueError('expected the end of the specified alternating stage')
    slot = plan['semantic_slot']
    model = LayeredAttributeCodec(SemanticAttributeCodec(slot['arm'], ModularCodecConfig.from_dict(slot['config'])),
                                  LayerConfig(**plan['channel']))
    model.load_state_dict(saved['state'])
    return model.eval().requires_grad_(False), plan, step


def paired(rows_a, rows_b, *, identities, tier, snr, seed, trials, views, scene, scope):
    groups = []
    for rows, identity in zip((rows_a, rows_b), identities):
        selected = sorted((r for r in rows if r['layer'] == tier and r['path'] == 'awgn'),
                          key=lambda r: r['trial'])
        if len(selected) != trials:
            raise ValueError('missing paired trials')
        for i, r in enumerate(selected):
            if (r['scene'] != scene or r['scope'] != scope or r['codec_id'] != identity or r['trial'] != i
                    or r['seed'] != seed+1000+i or r['snr_db'] != snr or r.get('condition_snr_db', snr) != snr
                    or [v['view'] for v in r['views']] != views):
                raise ValueError('paired evaluation settings differ')
        groups.append(selected)
    deltas = []
    for a, b in zip(*groups):
        if a['accounting']['total_channel_uses'] != b['accounting']['total_channel_uses']:
            raise ValueError('paired delivery costs differ')
        deltas.append(b['photo_psnr']-a['photo_psnr'])
    return dict(historical_photo_psnr=fmean(r['photo_psnr'] for r in groups[0]),
                supervised_photo_psnr=fmean(r['photo_psnr'] for r in groups[1]),
                gain_db=fmean(deltas), paired_trial_gain_db=deltas, views=len(views),
                channel_uses=[r['accounting']['total_channel_uses'] for r in groups[0]])


def main(history, photo, out, label, device_name):
    history, photo, out = (p.resolve() for p in (history, photo, out))
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (history, photo)):
        raise ValueError('use a separate output directory')
    models, plans, steps = zip(stage(history, label), stage(photo, label))
    base, treated = plans
    if (steps[0] != steps[1] or 'clean_photo_supervision' in base or not treated.get('clean_photo_supervision')
            or any(base.get(k) != treated.get(k) for k in base.keys() | treated.keys()
                   if k not in ('objective', 'clean_photo_supervision'))):
        raise ValueError('stage pair must share the same training settings except clean photo supervision')
    ids = [model.identity() for model in models]
    settings = argparse.Namespace(**base['evaluation'])
    spec = dict(step=steps[0], stage=label, history=str(history), photo=str(photo), codec_ids=ids,
                snrs=[5, 10, 15], condition='matched physical SNR', seed=settings.seed, trials=settings.trials,
                cost_protocol=base['cost_protocol'], quality_basis='reliable side files; attribute AWGN',
                trained_scene_scope='validation', heldout_scene_scope='test')
    if out.exists() and read(out/'plan.json') != spec:
        raise ValueError('output belongs to another diagnostic')
    json_write(out/'plan.json', spec)
    device = device_for(device_name)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    settings.record_symbol_diagnostics = False
    settings.grouped_attribute_supervision = False
    for model in models:
        model.to(device)
    encoders = [model.semantic.semantic_encoder.state_dict() for model in models]
    if encoders[0].keys() != encoders[1].keys() or any(not torch.equal(v, encoders[1][k])
                                                      for k, v in encoders[0].items()):
        raise ValueError('semantic encoders differ')
    for scene_spec in base['selected_scenes']:
        name = scene_spec['name']
        scene = endpoint_scene(scene_spec, base, models[0], out)
        trained = scene_spec['role'] == 'train'
        scope = 'validation' if trained else 'test'
        views = [str(v.image_name) for v in (scene.val_cameras if trained else scene.test_cameras)]
        cached = cache_scene(models[0], scene)['batches']
        clean_caches = [{}, {}]
        matrix = {}
        archive = [read(run/'evaluation'/f'{label}_end'/name/'summary.json')['rows']
                   for run in (history, photo)] if trained else None
        for snr in (10, 15, 5):
            settings.snr = snr
            for tier in (3, 1, 2, 'mixed'):
                if snr == 10 and archive is not None:
                    rows = archive
                else:
                    rows = []
                    for i, (model, arm) in enumerate(zip(models, ('historical', 'photo'))):
                        scene._progressive_clean_metrics = clean_caches[i]
                        folder = out/name/str(snr)/str(tier)/arm
                        rows.append(assess(model, scene, cached, settings, folder, scope=scope, layers=[tier],
                                           condition_snr=snr, paths=('awgn',)))
                cell = paired(*rows, identities=ids, tier=tier, snr=snr, seed=settings.seed, trials=settings.trials,
                              views=views, scene=name, scope=scope)
                matrix.setdefault(str(snr), {})[str(tier)] = cell
                json_write(out/name/'paired.json', matrix)
                print(f'{name} {snr} dB {tier}: paired photo gain {cell["gain_db"]:+.4f} dB', flush=True)
        del cached, scene
    json_write(out/'complete.json', dict(status='complete', step=steps[0], codec_ids=ids))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('history', 'photo', 'out'):
        parser.add_argument('--'+flag, required=True, type=Path)
    parser.add_argument('--stage', default='q2_pass_1')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    main(args.history, args.photo, args.out, args.stage, args.device)
