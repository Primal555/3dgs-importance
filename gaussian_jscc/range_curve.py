"""End-to-end range JSCC with a shared continuous waveform and a matched receiver."""
import math

import torch
from torch import nn

from .pair_analog import RANGE_FREQ
from .range_jscc import RangeLink, RangeRepair, RangeJSCC, WIDTH


class RangeCurve(nn.Module):
    """Learn the phase derivative and tone energy. The three axes use the same five tones."""
    intervals = 512
    step = 16. / intervals

    def __init__(self):
        super().__init__()
        self.register_buffer('grid', torch.linspace(0., 16., self.intervals + 1))
        # Start exactly at the phase baseline with equal power. The first phase remains
        # strictly increasing within (-pi, pi), even if other tones make many turns.
        self.register_buffer('base', torch.tensor(RANGE_FREQ / 8., dtype=torch.float32))
        self.register_buffer('span', torch.tensor([.2, .55, .8, 1., 1.]))
        self.rate = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32),
                                  nn.SiLU(), nn.Linear(32, 5))
        self.energy = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 5))
        for network in (self.rate, self.energy):
            nn.init.zeros_(network[-1].weight)
            nn.init.zeros_(network[-1].bias)

    def phases(self):
        centers = (self.grid[:-1] + self.step / 2) / 8. - 1.
        speed = self.base * torch.exp(self.span * self.rate(centers[:, None]).tanh())
        angle = torch.nn.functional.pad((speed * self.step).cumsum(0), (0, 0, 1, 0))
        return angle - angle[self.intervals // 2]

    def amplitude(self, snr):
        condition = [0., 0.] if snr is None else [(snr - 10.) / 5., 1.]
        logits = self.energy(self.grid.new_tensor(condition)).tanh()
        return (5. * logits.softmax(0)).sqrt()

    def interpolate(self, angles, s):
        t = s.reshape(-1) / self.step
        i = t.floor().long().clamp(0, self.intervals - 1)
        start = angles.index_select(0, i)
        diff = angles.index_select(0, i + 1) - start
        return start + (t - i)[:, None] * diff, diff / self.step

    def forward(self, logs, levels, lengths, tx_snr):
        theta, _ = self.interpolate(self.phases(), logs)
        wave = torch.stack((theta.cos(), theta.sin()), -1) * self.amplitude(tx_snr)[:, None]
        return wave.reshape(len(logs), WIDTH)


class CurveReceiver(RangeRepair):
    def __init__(self):
        super().__init__()
        self.curve = RangeCurve()
        self.difference = nn.Linear(WIDTH, WIDTH, bias=False)
        nn.init.zeros_(self.difference.weight)

    def inverse(self, iq, pilot, *, channel_power=None):
        # The receiver reconstructs its reference curves from its own weights and pilot.
        # All candidates have the same energy, so only the I/Q inner product is needed.
        curve = self.curve
        angles = curve.phases()
        # The mapper saw the physical channel. Combining copies changes the
        # posterior width, but does not change the energy chosen at transmission.
        physical = pilot if channel_power is None else channel_power
        snr = min(15., max(5., -10. * math.log10(physical))) if physical else 10.
        obs = iq.reshape(-1, 5, 2) * curve.amplitude(snr)[:, None]
        ref = torch.stack((angles.cos(), angles.sin()), -1).flatten(1)
        scores = obs.flatten(1) @ ref.T
        if pilot < 1.e-3:
            # At high precision the likelihood can be narrower than a grid interval.
            # Solve the continuous phase residual within the winning turn.
            x = curve.grid[scores.argmax(1)]
            a, b = obs.unbind(-1)
            for _ in range(2):
                theta, slope = curve.interpolate(angles, x)
                cos, sin = theta.cos(), theta.sin()
                residual = torch.atan2(b * cos - a * sin, a * cos + b * sin)
                weight = torch.linalg.vector_norm(obs, dim=-1) * slope
                step = (residual * weight).sum(1) / (slope * weight).sum(1).clamp_min(1e-12)
                x = (x + step).clamp(0., 16.)
        else:
            # Integrate over competing turns, preserving gradients through both the
            # received signal and the reference. Grid points are never transmitted.
            posterior = torch.softmax(scores * (2. / pilot), 1)
            x = posterior @ curve.grid
        return x.reshape(len(iq), 3)

    def forward(self, y, levels, lengths, pilot, *, repair=True, channel_power=None):
        restored, c = self.restore(y, levels, lengths, pilot, repair)
        iq = restored
        if repair and pilot:
            iq = restored + self.difference(y - restored)
        return self.inverse(iq, pilot, channel_power=channel_power), restored, c


class CurveRangeJSCC(RangeLink):
    version = 'range_curve_v2'
    slot = 2

    def __init__(self):
        super().__init__()
        self.receiver = CurveReceiver()

    @property
    def sender(self):
        return self.receiver.curve


MODELS = {cls.version: cls for cls in (RangeJSCC, CurveRangeJSCC)}
