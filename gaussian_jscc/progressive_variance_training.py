"""Paired q3 AWGN training with an unbiased conditional image-variance penalty."""
import argparse
from copy import deepcopy
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

import torch

from .budgeted_allocation_kernel import rng_state, set_rng
from .cli import device_for, seed_all
from .modular_experiment import json_write
from .perceptual_metrics import LPIPSEvaluator
from .perceptual_objective import PerceptualImageObjective
from .position_delivery import delivered_positions
from .progressive_attribute_channel import configure_stage, frozen_digest, load_semantic_slot, state_digest
from .progressive_attribute_evaluation import assess, layout_for
from .progressive_attribute_experiment import batch_objective, cache_scene, save
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .progressive_noise_decomposition import scene_report, verify_archive
from .progressive_pair_trial import save_states
from .progressive_q2_proxy import archived_updates
from .progressive_q3_finite_anchor import q3_gradient
from .progressive_receiver_trials import paired_results
from .render_validation import append_json
from .rendering import render
from .semantic_attribute_codec import render_geometry_batches
from .training import full_scene_step


ARMS = ('control', 'variance')


class PairRender:
    def __init__(self, scene, cameras, objective, weight):
        self.scene, self.cameras, self.objective, self.weight = scene, cameras, objective, weight
        self.means = {}

    def backward_scene(self, packed):
        # Two complete Gaussian scenes, one training camera's rasterizer graphs at a time.
        left, right = [x.detach().contiguous().requires_grad_() for x in packed.chunk(2, dim=-1)]
        records = []
        for cam in self.cameras:
            target = self.scene.reference.get(cam, packed.device)
            a, b = [render(raw, cam, self.scene.degree, self.scene.white_background) for raw in (left, right)]
            la, ma = self.objective(a, target)
            lb, mb = self.objective(b, target)
            base = .5*(la+lb)
            variance = .5*(a-b).square().mean()
            ((base+self.weight*variance)/len(self.cameras)).backward()
            records.append(dict(base_render=float(base.detach()), pair_variance=float(variance.detach()),
                                image_mse=.5*float((ma['image_mse']+mb['image_mse']).detach()),
                                image_ssim_loss=.5*float((ma['image_ssim_loss']+mb['image_ssim_loss']).detach())))
        packed.grad = torch.cat((left.grad, right.grad), dim=-1)
        self.means = {k: fmean(r[k] for r in records) for k in records[0]}
        return packed.new_tensor(self.means['base_render']+self.weight*self.means['pair_variance'])


def paired_forward(model, scene, data, q, cameras, scales, settings, centers, response_seed):
    features = data[..., :59]
    latent = data[..., 59:59+model.cfg.latent_dim]
    active = q > 0
    xyz = delivered_positions(features[..., :3], q, model.cfg)
    signal, gains = model.encode(latent, q, settings.snr, xyz=xyz)
    mask = model.symbol_mask(q, signal.shape[-1])
    power = signal.square().masked_fill(~mask, 0).sum() / (mask.sum()/2).clamp_min(1)
    branches = []
    for _ in range(2):
        received = model.transmit(signal, settings.snr)
        recovered, _ = model.receive(received, gains, q, xyz, settings.snr)
        pred = model.semantic.decode(recovered, active, xyz)
        branches.append(batch_objective(model, scene, data, q, cameras, scales, settings,
            response_centers=centers, response_seed=response_seed,
            reconstruction=(pred, recovered, {'transmitted_power': power})))
    (a, aux_a, m_a), (b, aux_b, m_b) = branches
    return torch.cat((a, b), -1), .5*(aux_a+aux_b), {k: .5*(v+m_b[k]) for k, v in m_a.items()}


def pair_step(model, scene, data, cameras, parent, settings, reference, weight):
    device = next(model.parameters()).device
    model.train()
    model.set_scene_geometry(scene.geometry)
    centers = torch.stack([cam.camera_center for cam in scene.cameras]).to(device)
    q = layout_for(scene, 3, settings.seed, layers=3)
    objective = PerceptualImageObjective('mse_ssim', settings.ssim_weight, device)
    render_task = PairRender(scene, cameras, objective, weight)
    def forward(batch, layout):
        return paired_forward(model, scene, batch, layout, cameras, parent['attribute_supervision']['scales'],
                              settings, centers, settings.seed+900001*reference)
    loss, metrics = full_scene_step(model, list(zip(data, q)), scene.geometry, settings.snr,
        'awgn', render_task, attr_weight=1., mode='replay', profile=True,
        **render_geometry_batches(model.semantic, scene, forward))
    # The generic xyz/attribute split assumes a single raw scene rather than two packed scenes.
    metrics.pop('scene_gradient_norms', None)
    metrics.update(render_task.means)
    metrics.update(base_loss=metrics['aux_loss']+metrics['base_render'],
                   variance_weight=weight, weighted_variance=weight*metrics['pair_variance'])
    return float(loss), metrics


def calibrate(model, update, ratio):
    rows = []
    for i in range(2):
        model.zero_grad(set_to_none=True)
        loss0, _ = update(i, 0.)
        base = q3_gradient(model)
        model.zero_grad(set_to_none=True)
        loss1, metrics = update(i, 1.)
        if not math.isclose(loss1-loss0, metrics['pair_variance'], abs_tol=1e-6, rel_tol=1e-3):
            raise RuntimeError('calibration did not repeat the same paired forward')
        added = q3_gradient(model)-base
        b, v = float(base.norm()), float(added.norm())
        if not all(math.isfinite(x) and x > 0 for x in (b, v)):
            raise RuntimeError('invalid calibration gradient norms')
        rows.append(dict(window=i+1, base_norm=b, unit_variance_norm=v,
                         cosine=float(torch.dot(base, added))/(b*v), variance=metrics['pair_variance']))
    model.zero_grad(set_to_none=True)
    weight = ratio*median(r['base_norm']/r['unit_variance_norm'] for r in rows)
    for row in rows:
        row['weighted_variance_to_base_gradient_ratio'] = weight*row['unit_variance_norm']/row['base_norm']
    return dict(weight=weight, target_initial_ratio=ratio, windows=rows)


def train(args, out, parent, settings, models, plan, history, device):
    latest = out/'checkpoints/latest.pt'
    latest.parent.mkdir(exist_ok=True)
    saved = torch.load(latest, map_location='cpu', weights_only=True) if args.resume and latest.exists() else None
    step = saved['step'] if saved else 0
    end = args.through_step if args.through_step is not None else len(history)
    if not 1 <= end <= len(history) or not 0 <= step <= len(history):
        raise ValueError('invalid optimizer step boundary')
    opts = {k:configure_stage(m, 3, plan['lr']) for k,m in models.items()}
    frozen = {k:frozen_digest(m) for k,m in models.items()}
    if saved:
        if saved['plan'] != plan:
            raise ValueError('paired checkpoint plan differs')
        for k,m in models.items():
            m.load_state_dict(saved['states'][k]['weights'])
            opts[k].load_state_dict(saved['states'][k]['adam'])
            if frozen_digest(m) != frozen[k]:
                raise ValueError('frozen state differs from the original codec')
    del saved
    if step >= end:
        return step
    teacher, _ = load_semantic_slot(parent['semantic_slot']['checkpoint'])
    if state_digest(teacher.state_dict()) != parent['local_response']['teacher_state_sha256']:
        raise ValueError('clean response teacher differs from source')
    teacher.to(device).eval().requires_grad_(False)
    scenes, batches, cameras = {}, {}, {}
    for spec in (s for s in parent['selected_scenes'] if s['role']=='train'):
        scene = endpoint_scene(spec, parent, models['control'], out, stream_images=True)
        for camera in scene.cameras:
            del camera.original_image
        scenes[scene.name] = scene
        cameras[scene.name] = {str(c.image_name):c for c in scene.cameras}
        batches[scene.name] = cache_scene(models['control'], scene, local_response=True,
                                           response_teacher=teacher)['training_batches']
    del teacher

    def run_step(model, i, w):
        # Same two independent channel draws in both arms. Replay restores each
        # batch state before drawing its A/B pair again in the backward pass.
        seed = settings.seed+1000003*(i+1)
        set_rng(torch.Generator(device=device).manual_seed(seed).get_state(), device)
        row = history[i]
        scene = scenes[row['scene']]
        cams = [cameras[scene.name][v] for v in row['views']]
        return pair_step(model, scene, batches[scene.name], cams, parent, settings, row['reference_update'], w)

    calibration_file = out/'calibration.json'
    if calibration_file.exists():
        calibration = json.loads(calibration_file.read_text())
    elif step:
        raise ValueError('checkpoint missing its fixed gradient calibration')
    else:
        calibration = calibrate(models['control'], lambda i,w:run_step(models['control'], i, w),
                                plan['gradient_ratio'])
        json_write(calibration_file, calibration)
    weight = calibration['weight']
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError('invalid variance weight')
    log = out/'loss.jsonl'
    if args.resume and (step or log.exists()):
        lines = log.read_bytes().splitlines(keepends=True)
        if len(lines) < step:
            raise ValueError('log is shorter than its checkpoint')
        tmp = log.with_suffix('.tmp')
        tmp.write_bytes(b''.join(lines[:step]))
        tmp.replace(log)
    for i in range(step, end):
        data, post = {}, None
        for k, model in models.items():
            opts[k].zero_grad(set_to_none=True)
            loss, metrics = run_step(model, i, weight if k == 'variance' else 0.)
            if not math.isfinite(loss):
                raise RuntimeError('nonfinite paired training loss')
            current = rng_state(device)
            if post is not None and not torch.equal(post, current):
                raise RuntimeError('paired runs consumed different channel noise')
            post = current
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            opts[k].step()
            data[k] = dict(loss=loss, gradient_norm=float(norm), **metrics)
        if i == 0:
            for key in ('base_loss', 'pair_variance', 'latent_loss'):
                if not math.isclose(data['control'][key], data['variance'][key], abs_tol=1e-7, rel_tol=1e-5):
                    raise RuntimeError('first paired update differs beyond its added loss')
        append_json(log, dict(step=i+1, scene=history[i]['scene'], views=history[i]['views'],
                              pair_seed=settings.seed+1000003*(i+1), arms=data))
        if (i+1)%10 == 0 or i == 0:
            print(f"{i+1}/{len(history)} {history[i]['scene']} " +
                  ' '.join(f'{k}={v["base_loss"]:.7g}' for k,v in data.items()), flush=True)
        if (i+1)%25 == 0 or i == 0 or i+1 == end:
            save_states(latest, models, opts, {}, i+1, plan, frozen)
    return end


@torch.no_grad()
def evaluate(out, models, plan, parent, settings, device):
    summary = {}
    metric = LPIPSEvaluator(device) if settings.lpips else None
    seeds = [settings.seed+1000+i for i in range(plan['variance_test_draws'])]
    for spec in parent['selected_scenes']:
        name = spec['name']
        scene = endpoint_scene(spec, parent, models['control'], out, stream_images=True)
        cached = cache_scene(models['control'], scene)['batches']
        results, moments = {}, {}
        for arm, model in models.items():
            folder = out/arm/'evaluation/test'/name
            rows = assess(model, scene, cached, settings, folder, scope='test', layers=(3,), actual=True,
                          paired_reconstruction=True, perceptual=metric)
            results[arm] = rows
            moment_file = folder/'conditional_variance.json'
            report = (json.loads(moment_file.read_text()) if moment_file.exists()
                      else scene_report(model, scene, settings, seeds))
            verify_archive(report, json.loads((folder/'summary.json').read_text()))
            json_write(moment_file, report)
            moments[arm] = report['view_means']
        scenespec = dict(tier=3, evaluation=vars(settings), control_codec_id=models['control'].identity())
        paired = paired_results(results['variance'], {'rows':results['control']}, scenespec, name,
                                scene.record['test_view_names'])
        baseline, treatment = moments['control'], moments['variance']
        summary[name] = dict(photo_delivery=paired, conditional_moments=moments,
                             variance_minus_control={k:treatment[k]-baseline[k] for k in baseline})
        json_write(out/'paired_results.json', summary)
        del cached, scene
        gc.collect()


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('use separate output and source directories')
    base, parent, settings, identity = load_endpoint(run)
    if (parent.get('total_updates') != 4400 or not parent.get('clean_photo_supervision')
            or not base.layer_config.neighbor_mixed_only or base.layer_config.q2_proxy_samples):
        raise ValueError('expected completed private128 4400-step alternating endpoint')
    if settings.views_per_step != 32:
        raise ValueError('expected the original 32-camera windows')
    phase = next(p for p in parent['alternating_schedule'] if p['name']=='q3_pass_2')
    history = archived_updates(run, phase, settings, [s for s in parent['selected_scenes'] if s['role']=='train'], tier=3)
    if len(history) != 250:
        raise ValueError('expected 250 archived q3 camera windows')
    settings.__dict__.update(parent['render_weights'])
    settings.local_response_weight = parent['local_response']['weight']
    settings.grouped_attribute_supervision = False
    seed_all(settings.seed)
    torch.set_num_threads(settings.cpu_threads)
    device = device_for(args.device)
    schedule_hash = hashlib.sha256(json.dumps([(r['scene'],r['views'],r['reference_update']) for r in history]).encode()).hexdigest()
    plan = dict(version='q3_two_draw_variance_v1', source_run=str(run), source_codec_id=identity,
                source_step=4400, total_updates=250, lr=1e-5, schedule_sha256=schedule_hash, gradient_ratio=.25,
                variance_test_draws=8, calibration_windows=2,
                training='E3/D3 only; two AWGN draws from one unchanged codeword per arm',
                variance_objective='0.5*MSE(render(A), render(B)); both branches differentiated',
                evaluation=vars(settings), **{k:parent[k] for k in ('selected_scenes','scene_records','local_response',
                    'attribute_supervision','semantic_slot','render_weights','channel','cost_protocol')})
    plan = json.loads(json.dumps(plan))
    if args.resume:
        if json.loads((out/'plan.json').read_text()) != plan:
            raise ValueError('resumed plan differs')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)
    neighbor = bool(base.neighbor_enabled)
    models = {k:deepcopy(base).to(device) for k in ARMS}
    # Frozen, byte-identical semantics can share cached decoder geometry between the arms.
    models['variance'].semantic = models['control'].semantic
    del base
    step = train(args, out, parent, settings, models, plan, history, device)
    if step < len(history):
        return
    for arm, model in models.items():
        model.neighbor_enabled.fill_(neighbor)
        model.eval().requires_grad_(False)
        save(out/arm/'checkpoints/final.pt', model, None, dict(step=step), dict(plan, arm=arm),
             parent['attribute_supervision']['scales'])
    json_write(out/'training_verified.json', dict(step=step, schedule_sha256=schedule_hash, arms=list(models)))
    if args.train_only:
        return
    evaluate(out, models, plan, parent, settings, device)
    for arm, model in models.items():
        json_write(out/arm/'complete.json', dict(status='complete', step=step, codec_id=model.identity()))
    json_write(out/'complete.json', dict(status='complete', step=step, codec_ids={k:v.identity() for k,v in models.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--through-step', type=int, help='checkpoint and return after this many steps per arm')
    parser.add_argument('--train-only', action='store_true', help='defer actual digital delivery until --resume')
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
