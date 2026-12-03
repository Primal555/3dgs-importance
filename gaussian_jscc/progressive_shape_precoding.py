"""Refine only the transmitted q3 increment against the frozen semantic shape."""
import math

import torch

from .data import to_raw
from .position_delivery import delivered_positions
from .semantic_attribute_codec import log_shape, reuse_decoder_geometry


def decoded_fields(model, latent, active, xyz, geometry):
    features = model.semantic.decode(latent, active, xyz)
    raw = to_raw(features.flatten(0, 1), geometry, model)
    fields = (log_shape(raw).flatten(1), raw[:, 3:4].sigmoid(), raw[:, 11:14], raw[:, 14:])
    return tuple(field.reshape(*active.shape, -1) for field in fields)


def block_errors(fields, targets, active):
    counts = active.sum(1).clamp_min(1)
    return torch.stack([((x-y).square().mean(-1) * active).sum(1) / counts
                        for x, y in zip(fields, targets)], dim=-1)


def equal_energy_step(signal, gradient, active, angle):
    """Take a bounded step on each original block's sphere, with zero padding."""
    gradient = gradient.masked_fill(~active[..., None], 0)
    axes = (1, 2)
    energy = signal.square().sum(axes, keepdim=True)
    tangent = gradient - signal * ((signal * gradient).sum(axes, keepdim=True) / energy.clamp_min(1e-20))
    length = torch.linalg.vector_norm(tangent, dim=axes, keepdim=True)
    angle = torch.as_tensor(angle, device=signal.device, dtype=signal.dtype)
    rotated = signal * angle.cos() - tangent * (angle.sin() * energy.sqrt() / length.clamp_min(1e-20))
    rotated = rotated * (energy.sqrt() / torch.linalg.vector_norm(rotated, dim=axes, keepdim=True).clamp_min(1e-20))
    return torch.where(length > 1e-16, rotated, signal)


@torch.no_grad()
def refine_increment(model, geometry, data, q, symbols, gains, snr, steps, angle):
    """The sender sees clean semantic information and never observes delivery noise or test images."""
    active = q > 0
    boundary = model.prefix_widths[2]
    prefix, initial = symbols[..., :boundary], symbols[..., boundary:]
    xyz = delivered_positions(data[..., :3], q, model.cfg)
    counts = active.sum(1)
    selected = initial
    selected_loss = torch.full((len(q),), float('inf'), device=q.device)
    selected_shape = torch.zeros_like(selected_loss)
    current = initial
    with reuse_decoder_geometry(model.semantic):
        clean = decoded_fields(model, data[..., 59:], active, xyz, geometry)
        for iteration in range(steps + 1):
            differentiate = iteration < steps
            with torch.set_grad_enabled(differentiate):
                tail = current.detach().requires_grad_(differentiate)
                recovered, _ = model.receive(torch.cat((prefix, tail), -1), gains, q, xyz, snr)
                fields = decoded_fields(model, recovered, active, xyz, geometry)
                if iteration == 0:
                    original = tuple(x.detach() for x in fields)
                    initial_errors = block_errors(original, clean, active)
                    scales = initial_errors.clamp_min(1e-8)
                    # Preserve existing opacity and appearance while targeting clean covariance.
                    targets = (clean[0], *original[1:])
                errors = block_errors(fields, targets, active)
                ratios = errors / scales
                loss = ratios[:, 0] + ratios[:, 1:].mean(-1)
                if differentiate:
                    gradient, = torch.autograd.grad(loss.sum(), tail)
                    if not torch.isfinite(gradient).all():
                        raise ValueError('nonfinite q3 sender gradient')
            if not torch.isfinite(loss).all():
                raise ValueError('nonfinite q3 sender objective')
            improved = loss < selected_loss
            selected = torch.where(improved[:, None, None], tail.detach(), selected)
            selected_loss = torch.minimum(selected_loss, loss.detach())
            selected_shape = torch.where(improved, errors[:, 0].detach(), selected_shape)
            if differentiate:
                current = equal_energy_step(tail.detach(), gradient, active, angle)

    before = initial.square().sum((1, 2))
    after = selected.square().sum((1, 2))
    torch.testing.assert_close(after, before, rtol=3e-6, atol=1e-7)
    displacement = torch.linalg.vector_norm(selected - initial, dim=(1, 2)) / before.sqrt().clamp_min(1e-10)
    if float(displacement.max()) > 2 * math.sin(steps * angle / 2) + 1e-5:
        raise ValueError('q3 correction exceeded its fixed displacement budget')
    return selected, dict(points=int(counts.sum()), blocks=len(q),
                          shape_before_sum=float((initial_errors[:, 0] * counts).sum()),
                          shape_after_sum=float((selected_shape * counts).sum()),
                          max_relative_displacement=float(displacement.max()),
                          max_relative_energy_error=float(((after-before).abs()/before.clamp_min(1e-10)).max()))


class ShapePrecoding:
    """Cache a single transmitted increment per scene batch for all paired deliveries."""
    def __init__(self, model, geometry, *, steps=4, angle=.04, blocks_per_solve=8):
        if (steps < 1 or not 0 < angle or steps * angle >= math.pi or blocks_per_solve < 1
                or not math.isfinite(angle)):
            raise ValueError('invalid q3 symbol refinement settings')
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('shape precoding requires a frozen codec in evaluation mode')
        self.model, self.geometry = model, geometry
        self.steps, self.angle, self.blocks_per_solve = steps, angle, blocks_per_solve
        self.cache = {}
        self.statistics = []

    @torch.no_grad()
    def __call__(self, data, q, symbols, gains, snr, first_block):
        if ((q[q > 0] != 3).any() or (q < 0).any() or not (q > 0).any(1).all()
                or self.model.layer_config.rates != (0, 8, 24, 48)):
            raise ValueError('shape precoding expects uniform q3 with its original padding')
        if first_block not in self.cache:
            parts = []
            for start in range(0, len(q), self.blocks_per_solve):
                span = slice(start, start + self.blocks_per_solve)
                refined, stats = refine_increment(self.model, self.geometry, data[span], q[span],
                                                  symbols[span], gains[span], snr, self.steps, self.angle)
                parts.append(refined.cpu())
                self.statistics.append(stats)
            self.cache[first_block] = torch.cat(parts)
        return torch.cat((symbols[..., :self.model.prefix_widths[2]], self.cache[first_block].to(symbols)), -1)
