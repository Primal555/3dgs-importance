"""A reliable, ordered coordinate grid with an optional AWGN-coded within-cell offset."""

from dataclasses import dataclass
import math
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import xyz_lossless
from .position_delivery import MORTON_XYZ


GROUP = 8
HEADER = struct.Struct('<4sBBH')
MAGIC = b'GJR1'


class GeometryResidualCodec(nn.Module):
    """Only live rows exchange messages within each group of eight original Morton slots."""

    def __init__(self, symbols, width=48):
        super().__init__()
        if symbols not in (1, 2):
            raise ValueError('expected one or two complex geometry symbols per retained point')
        self.symbols = symbols
        self.tx = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.code = nn.Linear(2 * width, 2 * symbols)
        self.rx = nn.Sequential(
            nn.Linear(2 * symbols + 4, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.offset = nn.Linear(2 * width, 3)

    @staticmethod
    def context(base, active):
        delta = (
            base
            - (base * active[..., None]).sum(1, keepdim=True)
            / active.sum(1, keepdim=True).clamp_min(1)[..., None]
        )
        relative = delta.sign() * delta.abs().log1p().clamp_max(5) / 5
        slot = torch.linspace(-1.0, 1.0, GROUP, device=base.device).expand(*active.shape)
        return torch.cat((relative, slot[..., None]), -1)

    @staticmethod
    def aggregate(h, active):
        mean = (h * active[..., None]).sum(1, keepdim=True) / active.sum(1, keepdim=True).clamp_min(1)[
            ..., None
        ]
        return torch.cat((h, mean.expand_as(h)), -1)

    def encode(self, target, base, active):
        h = self.tx(torch.cat((target, self.context(base, active)), -1))
        z = self.code(self.aggregate(h, active)).masked_fill(~active[..., None], 0.0)
        energy = z.square().sum((1, 2)) / (self.symbols * active.sum(1).clamp_min(1))
        return z / energy.clamp_min(1e-10).sqrt()[:, None, None]

    def decode(self, received, base, active):
        h = self.rx(torch.cat((received, self.context(base, active)), -1))
        return self.offset(self.aggregate(h, active)).tanh().masked_fill(~active[..., None], 0.0)


def spec(bits, symbols, promoted):
    if not 1 <= bits <= 16 or symbols not in (0, 1, 2) or not 0 <= promoted <= 4096:
        raise ValueError('invalid geometry format')
    if (bits == 16 and (symbols or promoted)) or (symbols and promoted):
        raise ValueError('invalid combination of geometry precision and enhancement')


def shifts(bits, promoted, count):
    # A reproducible subset of the original 256-point blocks receives one extra bit per axis.
    blocks = np.arange(count, dtype=np.int64) // 256
    rank = (blocks * 2654435761 % (1 << 32)) >> 20
    return (16 - bits - (rank < promoted).astype(np.int32))[:, None]


def frame(grid, q, bits, *, symbols=0, promoted=0, model_id=None):
    spec(bits, symbols, promoted)
    if bool(symbols) != (model_id is not None):
        raise ValueError('geometry residual model ID required for analogue enhancement')
    keep = q.numpy() > 0
    shift = shifts(bits, promoted, len(q))[keep]
    lower = (grid[keep] >> shift) << shift
    # Use the finest participating grid as the integer alphabet in this frame.
    storage_shift = 16 - bits - int(bool(promoted))
    payload = xyz_lossless.encode(lower >> storage_shift, MORTON_XYZ)
    if bits == 16:
        return payload
    digest = bytes.fromhex(model_id) if symbols else b''
    if symbols and len(digest) != 32:
        raise ValueError('invalid geometry model hash')
    return HEADER.pack(MAGIC, bits, symbols, promoted) + digest + payload


def read_base(data, q):
    """Decode only paid geometry bytes and the already delivered tier array, in original slot order."""
    if data.startswith(b'XZ16'):
        bits, symbols, promoted, digest, payload = 16, 0, 0, None, data
    else:
        if len(data) < HEADER.size:
            raise ValueError('truncated geometry file')
        magic, bits, symbols, promoted = HEADER.unpack_from(data)
        spec(bits, symbols, promoted)
        if magic != MAGIC or bits == 16:
            raise ValueError('unknown geometry file')
        end = HEADER.size + (32 if symbols else 0)
        digest = data[HEADER.size : end].hex() if symbols else None
        payload = data[end:]
    keep = q.cpu().numpy() > 0
    cells = xyz_lossless.decode(payload, int(keep.sum()), expected_method=MORTON_XYZ)
    shift = shifts(bits, promoted, len(q))[keep]
    width = 1 << shift
    lower = cells << (16 - bits - int(bool(promoted)))
    if np.any(lower + width > 65536) or np.any(lower % width):
        raise ValueError('geometry coordinates do not match their advertised grid')
    center = torch.zeros(len(q), 3)
    radius = torch.zeros(len(q), 1)
    radius[keep] = torch.from_numpy((width - 1).astype(np.float32) * 0.5)
    center[keep] = torch.from_numpy(lower.astype(np.float32)) + radius[keep]
    return center, radius, bits, symbols, digest


def grouped(rows):
    return F.pad(rows, (0, 0, 0, (-len(rows)) % GROUP)).reshape(-1, GROUP, rows.shape[-1])


def transmit(z, snr, generator, noiseless):
    if noiseless:
        return z
    noise = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)
    return z + noise * (10 ** (-snr / 20) / math.sqrt(2.0))


@dataclass
class GeometryDelivery:
    frame: bytes
    base: torch.Tensor
    received: np.ndarray


@torch.no_grad()
def make_delivery(data, grid, q, models, snr, seed, noiseless):
    center, radius, bits, k, digest = read_base(data, q)
    wire = np.empty((0, 2), dtype=np.float32)
    if k:
        model = models[digest]
        device = next(model.parameters()).device
        g = torch.Generator(device=device).manual_seed(seed)
        group_base = grouped(center) / (1 << (16 - bits))
        group_live = grouped((q > 0)[:, None]).squeeze(-1)
        target = grouped((torch.from_numpy(grid).float() - center) / radius.clamp_min(0.5))
        parts = []
        for x, c, live in zip(target.split(512), group_base.split(512), group_live.split(512)):
            live = live.to(device)
            z = model.encode(x.to(device).masked_fill(~live[..., None], 0.0), c.to(device), live)
            # Noise is drawn on transmitted rows only. The attribute link has its own generator.
            parts.append(transmit(z[live], snr, g, noiseless).reshape(-1, 2).cpu())
        wire = torch.cat(parts).numpy()
    return GeometryDelivery(data, center, wire)


@torch.no_grad()
def recover(data, q, wire, models, device):
    center, radius, bits, k, digest = read_base(data, q)
    keep = q.cpu() > 0
    if wire.dtype != np.float32 or wire.shape != (int(keep.sum()) * k, 2) or not np.isfinite(wire).all():
        raise ValueError('invalid received geometry symbols')
    base = center.to(device) / 65535
    if not k:
        return base, base
    if digest not in models or models[digest].symbols != k:
        raise ValueError('missing matching preinstalled geometry model')
    model = models[digest]
    rows = torch.zeros(len(q), 2 * k)
    rows[keep] = torch.from_numpy(np.array(wire, copy=True)).reshape(-1, 2 * k)
    parts = []
    group_live = grouped(keep[:, None]).squeeze(-1)
    for r, c, live in zip(grouped(rows).split(512), grouped(center).split(512), group_live.split(512)):
        parts.append(
            model.decode(r.to(device), c.to(device) / (1 << (16 - bits)), live.to(device)).reshape(-1, 3)
        )
    fine = (center.to(device) + radius.to(device) * torch.cat(parts)[: len(q)]) / 65535
    return base, fine
