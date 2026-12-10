"""Measure q0 removal before and after channel encoding on paired q1 deliveries."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .attribute_context_layout import masked_batch, scene_layout
from .modular_config import ModularCodecConfig
from .modular_experiment import json_write
from .progressive_allocation_codec import layout_from_table
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec
from .progressive_attribute_packet import export_packet, receive_packet
from .progressive_attribute_snr_check import endpoint_scene
from .rendering import render
from .semantic_attribute_codec import SemanticAttributeCodec


def layouts_for(scene, teacher):
    n = len(scene.raw)
    full = torch.ones(n, dtype=torch.long)
    if scene.name == 'truck':
        q = np.load(teacher/'deployment/selected_tiers.npy', allow_pickle=False)
        selection = json.loads((teacher/'deployment/selection.json').read_text())
        if (q.shape != (n,) or not np.isin(q, [0, 1, 2, 3]).all()
                or hashlib.sha256(q.tobytes()).hexdigest() != selection['tier_sha256']):
            raise ValueError('invalid teacher map or original PLY indexing')
        base = torch.from_numpy((q > 0).astype(np.int64))
        label = 'teacher'
    else:
        base = torch.zeros_like(full)
        for q, ids in zip(scene_layout(scene, 1, 700043), scene.group_ids):
            base[ids[ids >= 0]] = q[ids >= 0]
        label = 'structured'
    random = full.clone()
    random[torch.randperm(n, generator=torch.Generator().manual_seed(20261210))[:int((base == 0).sum())]] = 0
    return {'full': full, label: base, 'random': random}


def cheap_truck_layouts(scene, teacher_keep, visibility_run, out):
    """Rank original PLY rows using source-only observations from training cameras."""
    plan = json.loads((visibility_run/'plan.json').read_text())
    if (plan['scene']['fingerprint'] != scene.fingerprint or
            plan['scene']['resolution'] != scene.record['resolution']):
        raise ValueError('source visibility cache and probe scene differ')
    train = set(scene.record['train_view_names'])
    available = [(i, name) for i, name in enumerate(plan['preparation_view_names']) if name in train]
    if len(available) < 32:
        raise ValueError('need 32 eligible source training views')
    selected = [available[i] for i in torch.linspace(0, len(available)-1, 32).round().long().tolist()]
    mass = torch.zeros(len(teacher_keep), dtype=torch.float64)
    for index, name in selected:
        record = torch.load(visibility_run/'preparation/visibility'/f'{index:03d}.pt',
                            map_location='cpu', weights_only=True)
        if record['signature'] != plan['feature_signature'] or record['name'] != name:
            raise ValueError('visibility cache signature or camera mismatch')
        # Column 1 is log1p(sum of per-pixel T*alpha divided by image area).
        mass += record['features'][:, 1].double().expm1()
    opacity = torch.empty_like(mass)
    opacity[scene.order] = scene.raw[:, 3].double()
    count = int((teacher_keep == 0).sum())
    full = torch.ones_like(teacher_keep)
    masks = {'full': full}
    meta = dict(views=[name for _, name in selected], budget=count, rules={})
    for name, score in [('opacity', opacity), ('contribution', mass)]:
        if not torch.isfinite(score).all():
            raise ValueError('nonfinite source score')
        order = torch.argsort(score, stable=True)
        keep = full.clone()
        keep[order[:count]] = 0
        conservative = full.clone()
        conservative[order[:round(.05*len(full))]] = 0
        masks[name] = keep
        masks[name+'_5pct'] = conservative
        # Starting with cheap q0, restore exactly the points the teacher kept.
        masks[name+'_common'] = torch.maximum(keep, teacher_keep)
        meta['rules'][name] = dict(teacher_overlap=int(((keep == 0) & (teacher_keep == 0)).sum()),
                                   cutoff_ties=int((score == score[order[count-1]]).sum()),
                                   zero_score=int((score == 0).sum()))
    json_write(out/'cheap_rules.json', meta)
    return masks


def measure(raw, scene):
    raw = raw.cuda()
    result = {}
    for split, cameras in [('validation', scene.val_cameras), ('test', scene.test_cameras)]:
        rows = []
        for camera in cameras:
            img = render(raw, camera, scene.degree, scene.white_background)
            row = {'view': str(camera.image_name)}
            for name, target in [('source', scene.reference.get(camera, img.device)),
                                 ('photo', camera.original_image[:3].to(img.device))]:
                mse = (img-target).square().mean()
                row[name+'_mse'] = float(mse)
                row[name+'_psnr'] = float(-10 * mse.clamp_min(1e-12).log10())
            rows.append(row)
        result[split] = rows
    return result


@torch.inference_mode()
def evaluate(run, scene_name, teacher, out, cheap_visibility=None):
    ckpt = torch.load(run/'checkpoints/layer_01.pt', map_location='cpu', weights_only=True)
    plan = ckpt['plan']
    slot = plan['semantic_slot']
    model = LayeredAttributeCodec(SemanticAttributeCodec(slot['arm'], ModularCodecConfig.from_dict(slot['config'])),
                                 LayerConfig(**plan['channel']))
    model.load_state_dict(ckpt['state'])
    model.cuda().eval()
    del ckpt
    spec = next(s for s in plan['selected_scenes'] if s['name'] == scene_name)
    scene = endpoint_scene(spec, plan, model, out, stream_images=True)
    model.set_scene_geometry(scene.geometry)
    scene.cameras.clear()
    if scene_name == 'truck':
        teacher_plan = json.loads((teacher/'plan.json').read_text())
        suffix = Path(spec['ply']).parts[-5:]
        if Path(teacher_plan['spec']['ply']).parts[-5:] != suffix:
            raise ValueError('teacher and channel source PLY differ')
    masks = layouts_for(scene, teacher)
    if cheap_visibility is not None:
        masks = cheap_truck_layouts(scene, masks['teacher'], cheap_visibility, out)
    archive = json.loads((run/'evaluation/layer_01'/scene_name/'summary.json').read_text())['rows']
    for name, table in masks.items():
        layouts = layout_from_table(scene, table)
        cached = [masked_batch(model, f.cuda(), q.cuda()).cpu() for f, q in zip(scene.groups, layouts)]
        keep = table[scene.order].bool()
        for seed in range(1041, 1046):
            finite = seed == 1041
            trial_seed = 1042 if finite else seed
            trial = 'finite' if finite else str(seed)
            path = out/run.name/scene_name
            path.mkdir(parents=True, exist_ok=True)
            baseline = path/('full_'+trial+'.pt')
            with TemporaryDirectory(dir=out) as temp:
                packet = Path(temp)/'packet'
                measured, ledger = export_packet(model, scene, cached, layouts, 10., trial_seed, packet,
                                                 noiseless=finite)
                raw = receive_packet(model, packet)
            result = dict(name=name, seed=trial_seed, finite=finite, kept=int(keep.sum()), source_points=len(keep),
                          mask_sha256=hashlib.sha256(table.numpy().astype('uint8').tobytes()).hexdigest(),
                          codec_id=model.identity(), packet=measured, ledger=ledger, decoded=measure(raw, scene))
            if name == 'full':
                ref = next(r for r in archive if r['layer'] == 1 and r['seed'] == trial_seed and
                           r['path'] == ('finite_noiseless' if finite else 'awgn'))
                rows = result['decoded']['validation']
                if [v['view'] for v in rows] != [v['view'] for v in ref['views']]:
                    raise ValueError('archived validation cameras differ')
                error = max(abs(v[k] - w[k]) for v, w in zip(rows, ref['views']) for k in ('source_psnr','photo_psnr'))
                if error > 0.005:
                    raise ValueError(f'q1 archive mismatch: {error} dB')
                result['archive_error_db'] = error
                torch.save(raw, baseline)
            else:
                post = torch.load(baseline, map_location='cpu', weights_only=True)[keep]
                if not torch.equal(post[:, :3], raw[:, :3]):
                    raise ValueError('survivor row order or delivered XYZ changed')
                result['post_decode_removal'] = measure(post, scene)
            json_write(path/(name+'_'+trial+'.json'), result)
            print(run.name, scene_name, name, trial, flush=True)
        del cached
    for baseline in path.glob('full_*.pt'):
        baseline.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cheap-truck-visibility', type=Path,
                        help='evaluate source-only Truck rules using existing training-view captures')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    for run in args.runs:
        for name in (('truck',) if args.cheap_truck_visibility else ('truck', 'playroom')):
            evaluate(run, name, args.teacher, args.out, args.cheap_truck_visibility)
    json_write(args.out/'complete.json', {'runs': [p.name for p in args.runs], 'status':'complete'})


if __name__ == '__main__':
    main()
