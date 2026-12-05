"""Clean-render consistency for the channel's finite, noise-free q3 path."""
import math
from statistics import median

import torch

from .data import to_raw
from .optimization import preserved_rng
from .progressive_attribute_evaluation import decode_cached, layout_for, render_metrics
from .progressive_attribute_joint import validation_batches
from .render_objective import MultiViewRenderTask
from .rendering import RenderReference
from .semantic_attribute_codec import render_geometry_batches
from .training import full_scene_step


class FiniteRenderTask(MultiViewRenderTask):
    def __init__(self, cameras, reference, degree, white_background, weight):
        super().__init__(cameras, reference, degree, white_background)
        self.weight = weight

    def backward_scene(self, scene):
        mse = super().backward_scene(scene)
        scene.grad.mul_(self.weight)
        return mse * self.weight


def clean_target(model, scene, settings, frozen_inputs):
    cached = validation_batches(model, scene, frozen_inputs)
    layout = layout_for(scene, 3, settings.seed, layers=3)
    clean, _ = decode_cached(model, scene, cached, layout, settings.snr, settings.seed, clean=True)
    return RenderReference(clean, scene.degree, scene.white_background)


def finite_update(model, scene, cameras, settings, frozen_inputs, target, weight):
    """Recompute the AWGN update's deterministic codeword at the same weights."""
    model.set_scene_geometry(scene.geometry)
    layouts = layout_for(scene, 3, settings.seed, layers=3)
    task = FiniteRenderTask(cameras, target, scene.degree, scene.white_background, weight)

    def forward(features, q, cached):
        active = q > 0
        y = cached[0].to(features.device)
        pred, _, _ = model.forward_cached(features, y, q, settings.snr, noiseless=True)
        return to_raw(pred[active], scene.geometry, model), pred.new_zeros(()), {}

    loss, _ = full_scene_step(model, list(zip(scene.groups, layouts)), scene.geometry, settings.snr,
        'finite_noiseless', task, attr_weight=0.,
        **render_geometry_batches(model.semantic, scene, forward, frozen_inputs))
    return float(loss), sum(task.stats['view_mse']) / len(cameras)


def q3_gradient(model):
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()
                      if p.requires_grad and p.grad is not None])


def calibrate(model, optimizer, device, history, awgn, finite, target_ratio):
    """Measure separate gradients on unchanged weights and restore all noise RNGs."""
    records = []
    with preserved_rng(device):
        for i, row in enumerate(history):
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = awgn(row)
            noisy = q3_gradient(model)
            if i == 0:
                # This is the one window whose original weights equal the calibration weights.
                for key, actual in [('loss', loss), ('latent_loss', metrics['latent_loss']),
                                    ('grad_norm', float(noisy.norm()))]:
                    if not math.isclose(actual, row[key], rel_tol=1e-3, abs_tol=1e-7):
                        raise RuntimeError(f'matched AWGN first update differs from archive in {key}: '
                                           f'{actual} versus {row[key]}')
            optimizer.zero_grad(set_to_none=True)
            _, mse = finite(row, 1.)
            clean = q3_gradient(model)
            noisy_norm, clean_norm = float(noisy.norm()), float(clean.norm())
            if not all(math.isfinite(x) and x > 0 for x in (noisy_norm, clean_norm)):
                raise RuntimeError('invalid calibration gradient norm')
            records.append(dict(archived_step=row['step'], scene=row['scene'], awgn_loss=loss, finite_rgb_mse=mse,
                awgn_gradient_norm=noisy_norm, finite_unit_gradient_norm=clean_norm,
                gradient_cosine=float(torch.dot(noisy, clean))/(noisy_norm*clean_norm)))
    optimizer.zero_grad(set_to_none=True)
    weight = target_ratio * median(r['awgn_gradient_norm']/r['finite_unit_gradient_norm'] for r in records)
    for row in records:
        row['weighted_finite_to_awgn_gradient_ratio'] = (
            weight*row['finite_unit_gradient_norm']/row['awgn_gradient_norm'])
    return dict(weight=weight, target_ratio=target_ratio, first_awgn_matches_archive=True, windows=records)


@torch.no_grad()
def monitor(model, scene, cached, settings, reference, archive):
    """Midpoint image check with the original validation views and paired trial seeds."""
    model.eval()
    layouts = layout_for(scene, 3, settings.seed, layers=3)
    cameras = scene.val_cameras
    names = [str(c.image_name) for c in cameras]
    original = {(r['path'], r['trial']): r for r in archive['rows'] if r['layer'] == 3}
    rows = []
    for path in ('finite_noiseless', 'awgn'):
        for trial in range(1 if path == 'finite_noiseless' else settings.trials):
            seed = settings.seed+1000+trial
            historical = original[path, trial]
            if seed != historical['seed'] or names != [v['view'] for v in historical['views']]:
                raise ValueError('midpoint views or noise differ from the archived validation')
            raw, _ = decode_cached(model, scene, cached, layouts, settings.snr, seed,
                                   noiseless=path == 'finite_noiseless')
            result = render_metrics(raw, model, scene, cameras, None,
                                    extra_references={'versus_clean': reference.raw})
            rows.append(dict(path=path, trial=trial, seed=seed, **result,
                archived_final_photo_psnr=historical['photo_psnr']))
    return rows
