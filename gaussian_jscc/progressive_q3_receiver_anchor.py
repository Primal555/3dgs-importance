"""Calibrate a clean-image teacher on the actual noisy q3 receive path."""
import math
from statistics import median

import torch

from .budgeted_allocation_kernel import rng_state, set_rng
from .optimization import preserved_rng
from .progressive_q3_finite_anchor import q3_gradient


def receiver_adam_state(state, model):
    """Keep the original q3 decoder moments, in their original parameter order."""
    names = [name for name, _ in model.named_parameters()
             if name.startswith(('encoders.2.', 'decoders.2.'))]
    if len(state['param_groups']) != 1:
        raise ValueError('archived q3 Adam requires one parameter group')
    group = state['param_groups'][0]
    ids = [idx for name, idx in zip(names, group['params'], strict=True) if name.startswith('decoders.2.')]
    if len(ids) != len(list(model.decoders[2].parameters())):
        raise ValueError('archived q3 Adam does not match the decoder')
    return dict(state={idx: state['state'][idx] for idx in ids},
                param_groups=[dict(group, params=ids)])


def calibrate(model, optimizer, device, history, awgn, target_ratio):
    """Estimate the added term using exactly the same noisy forward in each pair."""
    records = []
    with preserved_rng(device):
        for i, row in enumerate(history):
            before = rng_state(device)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = awgn(row, 0.)
            baseline = q3_gradient(model)
            after = rng_state(device)
            if i == 0:
                # The archive trained both channel modules, so only forward values
                # have identical definitions in this decoder-only replay.
                for key, actual in [('loss', loss), ('latent_loss', metrics['latent_loss'])]:
                    if not math.isclose(actual, row[key], rel_tol=1e-3, abs_tol=1e-7):
                        raise RuntimeError(f'initial AWGN forward differs from archive in {key}')
            set_rng(before, device)
            optimizer.zero_grad(set_to_none=True)
            combined, paired = awgn(row, 1.)
            if (not torch.equal(rng_state(device), after) or
                    not math.isclose(combined-loss, paired['noisy_anchor_rgb_mse'],
                                     abs_tol=1e-6, rel_tol=1e-3)):
                raise RuntimeError('teacher path changed the underlying AWGN replay')
            added = q3_gradient(model) - baseline
            base_norm, added_norm = float(baseline.norm()), float(added.norm())
            if not all(math.isfinite(x) and x > 0 for x in (base_norm, added_norm)):
                raise RuntimeError('invalid calibration gradient norm')
            records.append(dict(archived_step=row['step'], scene=row['scene'], awgn_loss=loss,
                noisy_anchor_rgb_mse=paired['noisy_anchor_rgb_mse'], awgn_gradient_norm=base_norm,
                noisy_anchor_unit_gradient_norm=added_norm,
                gradient_cosine=float(torch.dot(baseline, added))/(base_norm*added_norm)))
    optimizer.zero_grad(set_to_none=True)
    weight = target_ratio * median(r['awgn_gradient_norm']/r['noisy_anchor_unit_gradient_norm'] for r in records)
    for row in records:
        row['weighted_anchor_to_awgn_gradient_ratio'] = (
            weight*row['noisy_anchor_unit_gradient_norm']/row['awgn_gradient_norm'])
    return dict(weight=weight, target_ratio=target_ratio, initial_awgn_forward_matches_archive=True, windows=records)
