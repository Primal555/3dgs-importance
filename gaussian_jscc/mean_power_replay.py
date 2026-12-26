"""同一实际基础段和噪声下回放学习倍率、固定倍率与收发失配。"""
import math

import torch

from .block_direction import RATIO
from .direction_distillation import overlap
from .directional_power import RANK
from .independent_direction import LOCAL, pad_blocks
from .mean_direction_model import grouped
from .mean_power import gain_map


def _energy(x):
    return x.double().unflatten(1, (-1, LOCAL)).square().sum((-1, -2))


@torch.no_grad()
def power_signals(model, z, noise, variance, segment, chunk, calibrated=None, *, extra_ratios=None):
    """正式接收只读本次收包。matched_gain 和 matched 在独立恢复后才使用发送端信息。"""
    if (chunk < 1 or noise.ndim != 3 or noise.shape[1:] != z.shape or not len(noise)
            or (calibrated is not None and not 1 <= calibrated < math.inf)):
        raise ValueError('功率回放的批量、试次或统一倍率错误')
    controls = {} if calibrated is None else {'fixed_ratio': RATIO, 'uniform_ratio': calibrated}
    if extra_ratios:
        reserved = {'independent', 'matched', 'matched_gain', 'natural', *controls}
        if (calibrated is None or reserved.intersection(extra_ratios)
                or not all(1 <= a < math.inf for a in extra_ratios.values())):
            raise ValueError('扫描需要已标定的存档、独立的名称和不小于 1 的有限倍率')
        controls.update(extra_ratios)
    clean = {'natural': z[None], 'independent': torch.empty_like(z[None])}
    clean.update({k: torch.empty_like(z[None]) for k in controls})
    noisy = {k: torch.empty_like(noise) for k in ('independent', 'matched', 'matched_gain', *controls)}
    noisy['natural'] = z[None]+noise
    code, live = pad_blocks(z, segment.counts)
    draws = torch.stack([pad_blocks(eps, segment.counts)[0] for eps in noise])
    sent = torch.empty_like(z)
    stats, ratios, frames = [], [], []
    drift, moved, mass = [], [], []
    common = model.basis[:, :RANK]
    # 每个物理块都在同一个批次内，混档只留实际交付的基础段行。
    offsets = [0]+segment.counts.cumsum(0).cpu().tolist()
    for start in range(0, len(code), chunk):
        end = min(start+chunk, len(code))
        sl = slice(offsets[start], offsets[end])
        mask, raw = live[start:end], code[start:end]
        x, m, n = grouped(raw, mask)
        valid = n > 1
        tx, gain = model.decide(m, n, None)
        frames.append(tx.repeat_interleave(LOCAL, 1)[mask])
        ratios.append(gain[valid])
        protected = {'independent': gain}
        protected.update({k: torch.full_like(gain, a) for k, a in controls.items()})
        energy = _energy(raw)
        mass.append(energy.sum())
        for label, strength in protected.items():
            wave, scale = gain_map(x, m, n, mask, common, tx, strength, None)
            power = _energy(wave)
            drift.append(((power.sum(1)-energy.sum(1)).abs()/energy.sum(1).clamp_min(1.e-30)).max())
            if label == 'independent':
                sent[sl] = wave[mask]
                original = power
            elif label == 'uniform_ratio':
                moved.append((power-original).abs().sum()*.5)
            for i in range(-1, len(noise)):
                obs = wave if i < 0 else wave+draws[i, start:end]
                var = 0. if i < 0 else variance
                y, mu, counts = grouped(obs, mask)
                rx, estimated = model.decide(mu, counts, var)
                selected = estimated if label == 'independent' else torch.full_like(estimated, controls[label])
                restored, inferred = gain_map(y, mu, counts, mask, common, rx, selected, var)
                if i < 0:
                    clean[label][0, sl] = restored[mask]
                    continue
                noisy[label][i, sl] = restored[mask]
                if label != 'independent':
                    continue
                # 保留本次收包和独立估幅，只依次给出正确倍率、正确倍率与方向。
                for key, frame in [('matched_gain', rx), ('matched', tx)]:
                    result, _ = gain_map(y, mu, counts, mask, common, frame, gain, var)
                    noisy[key][i, sl] = result[mask]
                stats.append(torch.stack(((overlap(tx, rx)*n.squeeze(-1)).sum(), n.sum(),
                                          ((estimated-gain).abs()*valid).sum(), valid.sum(),
                                          (inferred/scale-1).square().sum(), n.new_tensor(len(scale)))))
    frame = torch.cat(frames)
    values = torch.cat(ratios)
    if not values.numel():
        values = z.new_tensor([RATIO])
    similarity, points, mae, groups, mse, blocks = torch.stack(stats).sum(0)
    error = max(float((v-z).abs().max()) for v in clean.values())
    peak = float(torch.stack(drift).max())
    if (not peak < 2.e-6 or not error < 1.e-4
            or not all(torch.isfinite(y).all() for y in (*clean.values(), *noisy.values()))):
        raise ValueError('功率守恒、有限符号还原或带噪恢复异常')
    audit = dict(peak_group_energy_error=peak, finite_max_abs=error,
                 tx_rx=float(similarity/points), tx_common=float(overlap(frame, common).mean()),
                 relative_scale_rmse=float((mse/blocks).sqrt()), rx_ratio_mae=float(mae/groups.clamp_min(1)),
                 tx_ratio=float(values.mean()), tx_ratio_std=float(values.std(unbiased=False)),
                 ratio_p10_p50_p90=values.quantile(values.new_tensor([.1, .5, .9])).tolist(),
                 mismatch_error_over_noise=float((noisy['independent']-noisy['matched']).square().sum()
                                                 /noise.square().sum().clamp_min(1.e-20)))
    if controls:
        audit.update(training_ratio=calibrated,
                     group_energy_moved_pct=float(100*torch.stack(moved).sum()/torch.stack(mass).sum().clamp_min(1.e-30)))
    return clean, noisy, audit, frame, sent
