"""Symbol gains and a matching linear receiver for one progressive increment."""
import math

import torch
from torch import nn


class SymbolPower(nn.Module):
    def __init__(self, width, *, matched):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(width // 2))
        self.strength_logit = nn.Parameter(torch.tensor(-3.)) if matched else None
        if matched:
            self.register_buffer('mean', torch.zeros(width))
            self.register_buffer('second_moment', torch.eye(width))
        self.register_buffer('eye', torch.eye(width), persistent=False)
        self.collecting = False
        self.moment_sums = None

    def gains(self):
        return (math.log(2) * self.logits.tanh()).exp().repeat_interleave(2)

    def amplify(self, raw, active):
        # During full-scene replay collect once, without changing the prior between
        # the no-grad render and its differentiable replay.
        if self.collecting and torch.is_grad_enabled():
            with torch.no_grad():
                values = raw.detach()[active]
                sums = (values.sum(0), values.T @ values, len(values))
                if self.moment_sums is not None:
                    sums = tuple(a + b for a, b in zip(self.moment_sums, sums))
                self.moment_sums = sums
        return raw * self.gains()

    @torch.no_grad()
    def finish_step(self):
        self.collecting = False
        if self.moment_sums is None:
            return
        first, second, count = self.moment_sums
        self.mean.lerp_(first / count, .01)
        self.second_moment.lerp_(second / count, .01)
        self.moment_sums = None

    def recover(self, signal, scale, noise_variance):
        gain = self.gains()
        if self.strength_logit is not None and noise_variance > 0:
            # The pre-gain codeword x is observed as G*x + scale*n after
            # undoing the wire normalization. Form the estimator at the
            # current gain, with gradients through both the wire and the solve.
            covariance = self.second_moment - self.mean[:, None] * self.mean[None, :]
            covariance = covariance * gain[:, None] * gain[None, :]
            noise = (scale.square() * noise_variance)[:, None, None] * self.eye
            shrinkage, _ = torch.linalg.solve_ex(covariance + noise, noise)
            center = self.mean * gain / scale[:, None]
            correction = (signal - center[:, None]) @ shrinkage
            signal = signal - self.strength_logit.sigmoid() * correction
        return signal / gain
