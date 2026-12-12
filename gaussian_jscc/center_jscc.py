"""Neural descriptions of a page of up to four absolute subcenters."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class IqCurve(nn.Module):
    """Continuous source-to-IQ network. All interpolation features and IQ heads are learned."""
    def __init__(self, chunks, intervals=512):
        super().__init__()
        self.chunks = chunks
        self.features = nn.ParameterList(
            [nn.Parameter(torch.randn(1, 16, n + 1)) for n in (4, 16, 64, 256, intervals)])
        self.map = nn.Sequential(nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 2 * sum(chunks)))
        self.register_buffer('grid', torch.linspace(0., 1., intervals + 1))

    def normalize(self, x):
        parts = x.split([2 * n for n in self.chunks], dim=-1)
        return torch.cat([F.normalize(z, dim=-1) * math.sqrt(n)
                          for z, n in zip(parts, self.chunks)], dim=-1)

    def dictionary(self):
        x = sum(F.interpolate(a, len(self.grid), mode='linear', align_corners=True) for a in self.features)
        return self.normalize(self.map(x.squeeze(0).T))

    def encode(self, x, table):
        # The source is continuous. Indices and interpolation coefficients never leave the encoder.
        t = x.reshape(-1).clamp(0., 1.) * (len(table) - 1)
        i = t.long().clamp_max(len(table) - 2)
        z = torch.lerp(table[i], table[i+1], (t-i)[:, None])
        return self.normalize(z).view(*x.shape, table.shape[-1])

    @staticmethod
    @torch.no_grad()
    def nearest_segment(y, table):
        # A knot with high correlation can be on the wrong segment. Score the full
        # continuous first chunk, shared by every prefix, including interior optima.
        knots = table[:, :6].double()
        dot = y[:, :6].double() @ knots.T
        ab = (knots[:-1]*knots[1:]).sum(-1)
        aa = knots.square().sum(-1)
        u = (dot[:, :-1]*aa[1:] - dot[:, 1:]*ab).clamp_min(0)
        v = (dot[:, 1:]*aa[:-1] - dot[:, :-1]*ab).clamp_min(0)
        norm = (u.square()*aa[:-1] + v.square()*aa[1:] + 2*u*v*ab).clamp_min(1.e-30).sqrt()
        score = (u*dot[:, :-1] + v*dot[:, 1:]) / norm
        return score.argmax(1, keepdim=True)

    def continuous(self, y, table):
        left = self.nearest_segment(y, table)
        a, b = table[left, :6].double(), table[left+1, :6].double()
        query = y[:, None, :6].double()
        aa, ab, bb = a.square().sum(-1), (a*b).sum(-1), b.square().sum(-1)
        ya, yb = (query*a).sum(-1), (query*b).sum(-1)
        u, v = (ya*bb-yb*ab).clamp_min(0), (yb*aa-ya*ab).clamp_min(0)
        fraction = (v / (u+v).clamp_min(1.e-18)).float()
        return ((left + fraction) / (len(table)-1)).squeeze(1)

    def decode(self, received, table, power, repeat=None):
        """Score the whole learned curve before selecting a local position."""
        x = received.flatten(0, -2)
        if repeat is not None:
            x = x + F.pad(repeat.flatten(0, -2), (0, x.shape[1] - repeat.shape[-1]))
        if power == 0.:
            clean = received.flatten(0, -2)
            mean = self.continuous(clean, table)
            var = torch.zeros_like(mean)
        else:
            middle = self.normalize((table[1:]+table[:-1])*.5)
            dense = torch.cat((torch.stack((table[:-1], middle), 1).flatten(0, 1), table[-1:]))
            grid = torch.linspace(0., 1., len(dense), device=x.device)
            score = x @ dense[:, :x.shape[1]].T
            mass = (score * (2. / power)).softmax(1)
            mean = mass @ grid
            var = (mass * (grid - mean[:, None]).square()).sum(1)
        return torch.stack((mean, var), -1).view(*received.shape[:-1], 2)


class Page:
    """Public shape of the last, possibly incomplete, 128-group page."""
    def __init__(self, counts):
        if counts.ndim != 1 or not len(counts) or (counts <= 0).any() or (counts > 128).any():
            raise ValueError('invalid page sizes')
        n = (counts[:, None] - torch.arange(4, device=counts.device)*32).clamp(0, 32)
        self.valid = n > 0
        self.mass = n.float()
        left, right = n[:, :2].sum(1), n[:, 2:].sum(1)
        self.live = torch.stack((counts > 0, right > 0, n[:, 1] > 0, n[:, 3] > 0), 1)
        # Inverse of the existing tree averages. Masses count groups, including odd tails.
        top = torch.where(torch.arange(4, device=n.device) < 2, right[:, None], -left[:, None])
        self.mix = self.mass.new_zeros(len(n), 4, 4)
        self.mix[:, :, 0] = 1.
        self.mix[:, :, 1] = top / counts[:, None]
        for j, weight in enumerate((left, right)):
            i = 2*j
            self.mix[:, i:i+2, j+2] = torch.stack((n[:, i+1], -n[:, i]), 1) / weight[:, None].clamp_min(1)

    def split(self, centers):
        if centers.shape != (*self.valid.shape, 3):
            raise ValueError('expected a triplet per subcenter')
        mass = self.mass.view(-1, 2, 2, 1)
        pair = (centers.view(-1, 2, 2, 3)*mass).sum(2) / mass.sum(2).clamp_min(1)
        mid = (centers * self.mass[..., None]).sum(1) / self.mass.sum(1, keepdim=True)
        v = torch.stack((mid, pair[:, 0]-pair[:, 1], centers[:, 0]-centers[:, 1],
                         centers[:, 2]-centers[:, 3]), 1)
        return v * self.live[..., None]


class CenterJSCC(nn.Module):
    """Two shared-axis transmitters and an uncertainty-conditioned neural fusion receiver."""
    def __init__(self):
        super().__init__()
        self.root = IqCurve((3, 3, 3, 1, 1, 1), 1024)
        self.delta = IqCurve((3, 3, 2))
        self.absolute = IqCurve((3, 3, 3))
        self.fuse = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 32),
                                  nn.SiLU(), nn.Linear(32, 1))

    def tables(self):
        return self.root.dictionary(), self.delta.dictionary(), self.absolute.dictionary()

    def encode(self, page, centers, normalized, tables):
        root = self.root.encode(normalized[:, 0], tables[0])
        detail = self.delta.encode(normalized[:, 1:][page.live[:, 1:]], tables[1])
        extra = self.absolute.encode(centers[page.valid], tables[2])
        return root, detail, extra

    def primary(self, page, observed, scales, tables, power, copies=None):
        y0, y1 = observed
        r0, r1 = (None, None) if copies is None else copies
        root = self.root.decode(y0, tables[0], power, r0)
        details = self.delta.decode(y1, tables[1], power, r1)
        values = y0.new_zeros(len(y0), 4, 3, 2)
        values[:, 0] = root
        values[:, 1:][page.live[:, 1:]] = details
        mean, variance = values.unbind(-1)
        linear = torch.cat((mean[:, :1], (2*mean[:, 1:]-1.)*scales[:, 1:]), 1)
        var = torch.cat((variance[:, :1], 4*variance[:, 1:]*scales[:, 1:].square()), 1)
        return (page.mix @ linear)[page.valid], (page.mix.square() @ var)[page.valid]

    def fusion_logits(self, primary, direct, power, length):
        a, va = primary
        b, vb = direct
        gap = (a-b).abs()
        features = torch.stack((a, b, (va+1.e-12).log()/10., (vb+1.e-12).log()/10.,
                                (gap+1.e-7).log()/10., gap.new_full(gap.shape, power),
                                gap.new_full(gap.shape, length/9.)), -1)
        return self.fuse(features).squeeze(-1)

    def combine(self, primary, extra, table, power):
        a = primary[0]
        direct = self.absolute.decode(extra, table, power).unbind(-1)
        b = direct[0]
        if power == 0.:
            return a, b
        weight = self.fusion_logits(primary, direct, power, extra.shape[-1]//2).sigmoid()
        return torch.lerp(a, b, weight), b
