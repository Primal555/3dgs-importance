"""Power-constrained JSCC for one triplet of sibling-tree ranges per codeword."""
import math

import numpy as np
import torch
from torch import nn

START, STOP, SYMBOLS = 3, 10, 15
WIDTH = 2 * SYMBOLS


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))

    def forward(self, x):
        return x + self.net(x)


class RangeSender(nn.Module):
    def __init__(self):
        super().__init__()
        self.freq = nn.Parameter(torch.tensor([.5, 2., 8., 32.]).expand(3, -1).clone())
        self.level = nn.Embedding(STOP - START, 8)
        self.mapper = nn.Sequential(nn.Linear(38, 64), Residual(), Residual(), nn.Linear(64, WIDTH))

    def forward(self, logs, levels, lengths, tx_snr):
        phase = (logs[..., None] * self.freq).flatten(1)
        condition = logs.new_tensor([0., 0.] if tx_snr is None else [(tx_snr-10.)/5., 1.])
        features = torch.cat((logs / 8 - 1, phase.sin(), phase.cos(), self.level(levels - START),
                              lengths[:, None] / 32, condition.expand(len(logs), -1)), 1)
        z = self.mapper(features)
        return z * torch.rsqrt(z.square().sum(1, keepdim=True).clamp_min(1e-12) / SYMBOLS)


class RangeRepair(nn.Module):
    """Receiver accepts only decoded framing, noisy IQ and pilot power."""
    def __init__(self):
        super().__init__()
        self.level = nn.Embedding(STOP - START, 8)
        self.repair = nn.Sequential(nn.Linear(41, 64), nn.SiLU(), nn.Linear(64, WIDTH))
        nn.init.zeros_(self.repair[-1].weight)
        nn.init.zeros_(self.repair[-1].bias)

    def restore(self, y, levels, lengths, pilot, repair):
        if not math.isfinite(pilot) or pilot < 0:
            raise ValueError('invalid complex pilot noise power')
        log_power = y.new_full((len(y), 1), math.log10(max(pilot, 1e-3)) + 1.)
        c = torch.cat((self.level(levels - START), lengths[:, None] / 32, log_power,
                       y.square().sum(1, keepdim=True) / SYMBOLS), 1)
        sigma = math.sqrt(pilot * .5)
        if repair and sigma:
            restored = y + sigma * self.repair(torch.cat((y, c), 1))
        else:
            restored = y
        return restored, c

    def auxiliary(self, y, c, clean, pilot, physical_power):
        """This second differentiable pass trains only R, on the SAME noise sample."""
        if physical_power <= 0 or pilot <= 0:
            raise ValueError('codeword supervision requires a noisy visit')
        estimate = y.detach() + math.sqrt(pilot * .5) * self.repair(torch.cat((y, c), 1).detach())
        return (estimate - clean.detach()).square().sum(1).mean() / (SYMBOLS * physical_power)


class RangeReceiver(RangeRepair):
    def __init__(self):
        super().__init__()
        self.difference = nn.Linear(WIDTH, 64, bias=False)
        self.decode = nn.Linear(41, 64)
        self.head = nn.Sequential(Residual(), Residual(), nn.Linear(64, 3))
        nn.init.zeros_(self.difference.weight)
        # Keep the initial log2 estimate away from the two saturated endpoints.
        nn.init.xavier_uniform_(self.head[-1].weight, gain=.1)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, y, levels, lengths, pilot, *, repair=True):
        restored, c = self.restore(y, levels, lengths, pilot, repair)
        h = self.decode(torch.cat((restored, c), 1))
        if repair and pilot:
            h = h + self.difference(y - restored)
        return 8 * (1 + torch.tanh(self.head(h))), restored, c


class RangeLink(nn.Module):
    def _side(self, level, lengths):
        device = next(self.parameters()).device
        sizes = torch.as_tensor(lengths, device=device, dtype=torch.float32)
        return torch.full_like(sizes, level, dtype=torch.long), sizes

    @torch.no_grad()
    def encode_group(self, level, lengths, logs, tx_snr):
        levels, sizes = self._side(level, lengths)
        s = torch.as_tensor(logs, device=levels.device, dtype=torch.float32)
        wire = self.sender(s, levels, sizes, tx_snr)
        return wire.contiguous().cpu().numpy().view(np.complex64).reshape(len(logs), 3, 5)

    @torch.no_grad()
    def decode_group(self, level, lengths, received, pilot, *, repair=True):
        levels, sizes = self._side(level, lengths)
        iq = np.ascontiguousarray(received, dtype=np.complex64).view(np.float32).reshape(len(lengths), WIDTH)
        logs, _, _ = self.receiver(torch.from_numpy(iq).to(levels.device), levels, sizes, pilot, repair=repair)
        return logs.cpu().double().numpy()


class RangeJSCC(RangeLink):
    version = 'range_repair_v1'
    slot = 1

    def __init__(self):
        super().__init__()
        self.sender = RangeSender()
        self.receiver = RangeReceiver()
