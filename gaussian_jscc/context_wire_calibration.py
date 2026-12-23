"""固定实际收包，检查每个属性增量的逐点和邻域码字修正。"""
from dataclasses import replace
from itertools import product
import math
from statistics import mean

import torch

from .attribute_neighborhood import neighborhood, received_context
from .data import Geometry, to_raw
from .online_geometry_scene import BLOCK, receiver_batches
from .pair_frame import source_order
from .pointnet_context import gather
from .progressive_allocation_codec import allocated_packet
from .semantic_attribute_codec import reuse_decoder_geometry


GRID = (0., .5, 1., 1.5)
BASE = (1., 1.)
TRIALS = (BASE, (1., 0.), (0., 1.), (0., 0.))
TRIALS += tuple(p for p in product(GRID, repeat=2) if p not in TRIALS)


def check_endpoint(attr):
    wire = attr.wire_repair
    if (attr.training or wire is None or wire.training or wire.mode != 'full' or wire.disabled_tiers
            or wire.repaired_prefix or attr.layer_config.separate_repairs or attr.matcher is not None
            or attr.q1_receiver is not None or bool(attr.neighbor_enabled) or attr.symbol_power is not None
            or attr.attribute_context is None or any(hasattr(m, 'cooperation') for m in attr.attribute_context)
            or tuple(attr.prefix_widths) != (0, 16, 48, 96)):
        raise ValueError('需要当前三档属性邻域和逐段码字修复端点')


class Transmission:
    """整场景仅编码一次。按原 Morton 槽生成独立噪声，然后按同一收包行序取出。"""
    @torch.no_grad()
    def __init__(self, attr, scene, q, batch, encode_batch):
        self.clean, _ = allocated_packet(scene, attr, q, 3, 10., 0, batch,
                                         encode_batch=encode_batch, attribute_noiseless=True)
        self.ids = torch.as_tensor(source_order(q[scene.order].numpy())[0], device=attr.attr_mean.device)
        self.blocks, self.batch = scene.blocks, batch
        self.mask = attr.symbol_mask(self.clean.tiers, self.clean.received.size(-1))

    @torch.no_grad()
    def draw(self, attr, seed):
        z = self.clean.received
        g = torch.Generator(device=z.device).manual_seed(seed+56)
        noise = z.new_empty(self.blocks, BLOCK, z.shape[-1])
        for part in noise.split(self.batch):
            part.copy_(attr.transmit(torch.zeros_like(part), 10., generator=g))
        observed = (z + noise.flatten(0, 1)[self.ids]).masked_fill_(~self.mask, 0.)
        return replace(self.clean, received=observed)


@torch.no_grad()
def apply_factors(attr, factors):
    """将共享系数并入原接收端的两个线性输出层，发送端不读取系数。"""
    check_endpoint(attr)
    if len(factors) != 3 or any(tuple(p) not in TRIALS for p in factors):
        raise ValueError('需要三段有效的逐点及邻域系数')
    for layer, (own, peer) in zip(attr.wire_repair.layers, factors, strict=True):
        for projection, factor in ((layer.own[-1], own), (layer.context.readout[-1], peer)):
            projection.weight.mul_(factor)
            projection.bias.mul_(factor)


class BlockReplay:
    """缓存同一批收包的 KNN、逐段修正和前缀状态。变更的段及后续段重新解码。"""
    def __init__(self, attr, z, scales, q, xyz, sigma):
        z = attr.undo_protection(z)
        self.attr, self.z, self.scales, self.q, self.xyz = attr, z, scales, q, xyz
        self.sigma = sigma
        self.graph = graph = neighborhood(attr.neighbor, xyz, q > 0)
        geometry = (graph.ids, graph.valid, graph.position[..., :4])
        self.donors = gather(q, graph.ids)
        self.last = scales.size(1)
        arrived = (q >= self.last) | (graph.valid & (self.donors >= self.last)).any(-1)
        self.last_covers_all = bool((arrived | (q == 0)).all())
        self.base = torch.empty_like(z)
        self.parts = []
        for tier, head in enumerate(attr.wire_repair.layers[:self.last], 1):
            valid = attr.symbol_mask(q, head.end)
            restored, parts = head(z, valid, scales[:, :tier].log2(), sigma, geometry,
                                   None, None, 'full', return_parts=True)
            inactive = (q < tier)[..., None]
            self.base[..., head.start:head.end] = restored.masked_fill(inactive, 0)
            self.parts.append(tuple(x.masked_fill(inactive, 0) for x in parts))
        self.states = self.advance(self.base, [])

    def advance(self, signal, prefix):
        previous = prefix[-1] if prefix else signal.new_zeros(*self.q.shape, self.attr.cfg.latent_dim)
        for tier in range(len(prefix)+1, self.last+1):
            if self.attr.layer_config.spatial_prefix:
                previous, _ = self.attr.advance_spatial(signal, self.scales, prefix, self.q, 10.,
                                                        self.graph, self.sigma)
            else:
                previous = self.attr.advance(tier, signal, self.scales, previous, self.q >= tier, 10.,
                                             graph=self.graph, noise_std=self.sigma)
            prefix.append(previous)
        return prefix

    def decode(self, tier, factors):
        states = self.states
        if tier <= self.last and factors != BASE:
            own, peer = self.parts[tier-1]
            lo, hi = self.attr.prefix_widths[tier-1:tier+1]
            signal = self.base.clone()
            signal[..., lo:hi] += (factors[0]-1)*own + (factors[1]-1)*peer
            states = self.advance(signal, states[:tier-1])
        layers = self.attr.attribute_context
        if self.attr.layer_config.spatial_prefix:
            y = states[-1]
        elif self.last_covers_all:
            # 最后一段覆盖每个有效点时，先前各段的邻域修正都会被同步替换。
            delta = layers[self.last-1].receiver(states, self.q, self.graph, self.sigma,
                                                 donor_tiers=self.donors)
            y = states[-1] + delta
        else:
            y = received_context(layers, states, self.q, self.graph, self.sigma)
        return self.attr.semantic.decode(y, self.q > 0, self.xyz)


class Replay:
    @torch.no_grad()
    def __init__(self, attr, packet, rx, batch):
        check_endpoint(attr)
        self.geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
        attr.set_scene_geometry(self.geom)
        self.attr, self.packet = attr, packet
        self.cache = [(rows, live, BlockReplay(attr, z, scales, q, xyz, math.sqrt(rx.power*.5)))
                      for rows, _, live, z, scales, q, xyz in receiver_batches(packet, rx, batch, rx.unit)]

    @torch.no_grad()
    def scenarios(self, tier, pairs):
        attr = self.attr
        attr.set_scene_geometry(self.geom)
        out = self.packet.received.new_empty(len(pairs), len(self.packet.tiers), 3+attr.attr_mean.numel())
        for rows, live, chunk in self.cache:
            with reuse_decoder_geometry(attr.semantic):
                for result, pair in zip(out, pairs, strict=True):
                    result[rows] = to_raw(chunk.decode(tier, pair)[live], self.geom, attr)
        return out

    @torch.no_grad()
    def errors(self, clean, tier):
        """真实发送信号只在离线度量中出现，按实发的 I/Q 维度统计均方误差。"""
        lo, hi = self.attr.prefix_widths[tier-1:tier+1]
        totals = clean.received.new_zeros(5, dtype=torch.float64)
        n = 0
        for rows, live, chunk in self.cache:
            if tier > chunk.last:
                continue
            ids = chunk.q >= tier
            target = clean.received[rows, lo:hi][ids[live]]
            error = chunk.z[..., lo:hi][ids]-target
            own, peer = (v[ids] for v in chunk.parts[tier-1])
            totals += torch.stack([x.square().sum(dtype=torch.float64) for x in
                                   (error, error+own, error+peer, error+own+peer, target)])
            n += target.numel()
        names = ('raw', 'own', 'peer', 'both', 'signal')
        return dict(real_dimensions=n, **dict(zip(names, (totals/n).tolist())))


def select_factors(rows):
    """各段独立按训练视角选一次。每个场景、布局和噪声试次等权。"""
    factors, risk = [], {}
    if not rows or any(r['split'] != 'train' for r in rows):
        raise ValueError('修正系数只用训练视角标定')
    for tier in ('1', '2', '3'):
        items = [r['segments'][tier]['candidates'] for r in rows if tier in r['segments']]
        if not items or any([tuple(x['factors']) for x in item] != list(TRIALS) for item in items):
            raise ValueError('训练组缺少配对测量')
        values = [mean(item[i]['loss']/item[0]['loss'] for item in items) for i in range(len(TRIALS))]
        best = min(range(len(values)), key=values.__getitem__)
        risk[tier] = [dict(factors=list(p), relative_loss=v) for p, v in zip(TRIALS, values)]
        factors.append(list(TRIALS[best]))
    return dict(factors=factors, risk=risk)
