"""Differentiable three-round coordinate JSCC on live Morton blocks."""
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .center_detail import detail_wave, normalize, unpack_details
from .center_full_link import gain_signal, world_signal, world_tensor
from .center_jscc import CenterJSCC, IqCurve
from .center_link import Section, pilot, send
from .center_refinement import Reception, Refinement, channel
from .center_reliability import Reliability, differentiable_evidence, third_round
from .detail_reliability import DetailContext, messages, peer_features, provisional
from .gain_rounds import GainPrior
from .geometry_reliability import (ScaleContext, preliminary, range_data, range_moments,
                                   variance_from_copies)
from .geometry_rounds import RangeEvidence, detail_heads, detail_waves, range_wave
from .lower_jscc import network, supplement_wave
from .lower_precision import ScalePrecision
from .observation_reliability import ObservationTrust, choices
from .range_curve import CurveRangeJSCC
from .receiver_risk_experiment import upper_batch
from .receiver_world_risk import leaf_paths
from .shared_displacement import SplitTrust, footprint, split_features
from .sibling_position_channel import analyze, tree_sizes
from .tree_reliability import TreePrior, tree_features


STAGES = ('codec', 'receiver', 'render')


@dataclass
class ReceptionResult:
    unit: torch.Tensor
    frame: torch.Tensor
    gains: torch.Tensor
    power: float
    pilot_power: float
    fields: dict
    local: torch.Tensor
    log_range_mse: torch.Tensor
    acceptance: torch.Tensor

    def xyz(self, unit):
        return self.frame[:3]+unit*self.frame[3:]


@dataclass
class OffsetTrace:
    """仅在收包完成后供损失计算和离线分项替换使用。"""
    origin: torch.Tensor
    rows: torch.Tensor
    weights: torch.Tensor
    recovered: torch.Tensor
    target: torch.Tensor
    log_ratio: torch.Tensor
    lengths: tuple

    def project(self, values):
        return (values[self.rows]*self.weights[:, :, None]).sum(1)


def recompute(function, *args, **kwargs):
    # Only deterministic posterior calculations are replayed. Channel draws are outside.
    if torch.is_grad_enabled():
        return checkpoint(function, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
    return function(*args, **kwargs)


class OnlineGeometry(nn.Module):
    # 只影响接收端逐节点后验的执行分片。每 32 个节点共享的量程须完整保留。
    detail_nodes = 512

    def __init__(self):
        super().__init__()
        self.center = CenterJSCC()
        self.ranges = CurveRangeJSCC()
        self.head = Reliability()
        self.fine = Refinement()
        self.net = network()
        self.scale = ScalePrecision()
        self.third = RangeEvidence()
        self.heads = detail_heads(self.net)
        self.local = DetailContext()
        self.tree = TreePrior()
        self.scale_context = ScaleContext()
        self.ranker = ObservationTrust()
        self.gate = SplitTrust()
        self.cooperation = None
        self.vector = None
        self.center_tail = None
        self.relative_tail = None
        # Independent installed models for scene bounds and block gains.
        self.frame_curve = IqCurve((3, 3, 3, 1, 1, 1), 1024)
        self.gain_curve = IqCurve((2,), 64)
        self.gain_prior = GainPrior(torch.zeros(3), torch.ones(3))
        self.gain_normalizer = None
        self.register_buffer('mean', torch.zeros(8, 3))
        self.register_buffer('std', torch.ones(8, 3))

    def stage(self, name):
        if name not in STAGES:
            raise ValueError(name)
        self.zero_grad(set_to_none=True)
        self.requires_grad_(False)
        if name in ('codec', 'render'):
            for module in (self.center, self.ranges, self.fine, self.net, self.scale.curve,
                           self.third, self.heads):
                module.requires_grad_(True)
        if name in ('receiver', 'render'):
            for module in (self.head, self.center.fuse, self.fine.precision, self.scale_context,
                           self.local, self.tree, self.ranker, self.gate):
                module.requires_grad_(True)
        # The range receiver's curve is also its sender. Leave it frozen in receiver mode.
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def common(self, geom, gains, db, seed, *, gain_counts=None):
        table = self.gain_curve.dictionary()
        live = None
        if gain_counts is not None:
            n = torch.as_tensor(gain_counts, device=gains.device)
            if (gains.ndim != 2 or n.shape != gains.shape[:1] or n.is_floating_point()
                    or (n < 1).any() or (n > gains.shape[1]).any()):
                raise ValueError('invalid per-block gain counts')
            live = torch.arange(gains.shape[1], device=n.device)[None] < n[:, None]
        encoded = gains if self.gain_normalizer is None else self.gain_normalizer.encode(gains)
        sent = encoded if live is None else encoded[live]
        copies = torch.stack([gain_signal(sent, self.gain_curve, table, seed+i, db)
                              for i in (37, 33, 34)])
        power = variance_from_copies(copies)
        observations = copies.mean(0)
        if live is not None:
            # Restore tier columns for their respective priors only after actual transmission.
            dense = observations.new_zeros(*gains.shape, 4)
            dense[live] = observations
            observations = dense
        received = self.decode_gains(observations, table, power)
        if live is not None:
            received.masked_fill_(~live, 1.)
        return self.frame_packet(geom, received, copies, power, db, seed)

    def decode_gains(self, observations, table, power):
        received = self.gain_prior.receive_tensor(observations, self.gain_curve, table, power/3)
        return received if self.gain_normalizer is None else self.gain_normalizer.decode(received)

    @torch.no_grad()
    def frame_packet(self, geom, received, copies, power, db, seed):
        bounds = torch.cat((geom.lower, geom.span)).to(copies.device)
        table = self.frame_curve.dictionary()
        wave = world_signal(bounds, self.frame_curve, table, seed+36, db)
        frame = world_tensor(wave, self.frame_curve, table, power)
        return (frame, received, power, pilot(copies, seed, db),
                dict(pilot=32, gain=copies.numel()//2, frame=wave.numel()//2))

    def coarse_centers(self, points, counts, geom, frame, power, db, seed):
        x, _, span = upper_batch(points, counts, geom)[:3]
        x, span = x.to(frame), span.to(frame)
        # Section sizes and tree topology are public. Values are carried only by the waves.
        page = Section(torch.as_tensor(tree_sizes(counts)[1], device=x.device))
        curves = self.center.tables()
        source, logs = page.normalize(x)
        root, detail, extra = self.center.encode(page, x, source, curves)
        scale = self.ranges.sender(logs, page.levels, page.lengths, db)
        streams = root, detail, scale, extra
        wave = send(page, streams, 'joint', 9, True, seed, db)
        third = third_round(page, streams, 9, seed, db)
        obs = differentiable_evidence(self.center, self.ranges, page, curves, wave, power, 9, third)
        rx = Reception(obs.fuse(self.head)[0], obs.tree, obs.direct, frame[3:], power)
        return x[page.valid], span, rx, dict(upper_two=len(wave), upper_third=len(third))

    def upper(self, points, counts, geom, frame, power, db, seed):
        x, span, rx, fields = self.coarse_centers(points, counts, geom, frame, power, db, seed)
        if self.center_tail is not None:
            from .context_center import estimate
            centers, uses = estimate(self.fine, self.center_lookup, self.center_tail, x, span, rx, db, seed, 6)
            return centers, dict(**fields, refinement=uses)
        table = self.fine.curve.dictionary()
        fine = channel(self.fine, x, span, db, seed, 6, table)
        centers = self.fine.decode(fine.reshape(-1, 3, 12), table, rx).center
        return centers, dict(**fields, refinement=len(fine))

    def scales(self, wire, counts, fine, msg, power):
        fields = list(unpack_details(wire, counts))
        lengths = [len(s) for _, s, _, _ in fields]
        sizes = torch.cat([s for _, s, _, _ in fields])
        levels = torch.cat([torch.full_like(s, j) for j, s, _, _ in fields])
        first = torch.cat([r for _, _, r, _ in fields])
        obs, refs, grid = range_data(self.ranges, self.scale, self.third, power, first, fine, msg)
        prior = dict(mean=self.mean, std=self.std)
        moments = partial(recompute, range_moments)
        x, mu, std = preliminary(obs, refs, grid, power, levels, sizes, prior, moments=moments)
        shift, spread = self.scale_context(x)
        mean, sigma = mu+std*shift, std*spread
        if self.relative_tail is not None:
            from .relative_channel import range_centroids
            result = [range_centroids(y, refs, grid, power, m, s)
                      for y, m, s in zip(obs.split(384), mean.split(384), sigma.split(384))]
            logs, bins = zip(*result)
            return (torch.cat(logs).reshape(-1, 3).split(lengths),
                    torch.cat(bins).reshape(-1, 3, bins[0].shape[-1]).split(lengths))
        parts = [moments(y, refs, grid, power, m, s, variance=False)
                 for y, m, s in zip(obs.split(384), mean.split(384), sigma.split(384))]
        return torch.cat(parts).reshape(-1, 3).split(lengths)

    def decide(self, obs, refs, values, prior, power, context, log, level, support, scale):
        x, c = choices(obs, refs, values, prior, power, self.local, self.tree,
                       context, log, level, shared=True)
        proposal = self.ranker(x[:, :28].contiguous(), c)[0]
        gate = self.gate(split_features(x, c, proposal, support, scale))
        return c[:, 0], c[:, 0]+gate*(proposal-c[:, 0]), gate

    def lower(self, wire, counts, extra, logs, power, span, support, *, bins=None, relative_probe=None):
        batch = self.detail_nodes
        if batch <= 0 or batch % 32:
            raise ValueError('位移解码分片必须是 32 个节点的正整数倍')
        net, heads = self.net, self.heads
        if self.vector is not None:
            net = [*self.vector.features, *list(net)[3:]]
            heads = [*self.vector.embeddings, *list(heads)[3:]]
        fields = list(messages(net, heads, wire, counts, extra))
        if self.relative_tail is not None:
            from .relative_channel import prefix_candidates
            if bins is None or self.cooperation is not None:
                raise ValueError('第三轮位移缺少匹配的量程后验或使用了冲突的收发器')
            # 从合并的三轮信号分出实际位移观测。前两轮与最细三层已冻结。
            tail = [f[2][:, -2:] for f in fields[3:]]
            fields = [(j, s, y.detach(), r, v, p) if j < 3 else
                      (j, s, y[:, :-2].detach(), r[:, :-2], v, p) for j, s, y, r, v, p in fields]
        if self.vector is not None:
            fields[:3] = self.vector.receive(fields[:3], counts, logs[:3], power, span)
        if self.cooperation is not None:
            fields[:3] = self.cooperation.receive(fields[:3], counts, logs[:3], power)
        previews, scales = [], []
        for j, sizes, obs, refs, values, prior in fields:
            previews.append(torch.cat([recompute(provisional, y, refs, values, prior, power)
                                       for y in obs.split(2046)]))
            scales.append(torch.repeat_interleave(logs[j], sizes, dim=0, output_size=len(obs)//3))
        context = tree_features(previews, scales, counts)
        result, gates, start = [], [], 0
        for j, sizes, obs, refs, values, prior in fields:
            peer = peer_features(previews[j], sizes, logs[j], j, power)
            features = torch.cat((peer, context[j].reshape(-1, 36)), 1)
            units = scales[j].exp2()/65535.
            for i in range(0, len(units), batch):
                n = min(batch, len(units)-i)
                sl = slice(3*i, 3*(i+n))
                u = units[i:i+n]
                if self.relative_tail is not None and j >= 3:
                    # 高五层每 32 个节点共享量程，末尾允许不足一组。
                    candidates, probs, *indices = prefix_candidates(
                        obs[sl], refs, values, prior, power, features[sl], self.local, self.tree,
                        return_indices=relative_probe is not None)
                    ranges = bins[j][i//32:(i+n+31)//32]
                    signal = tail[j-3][sl]
                    recovered = recompute(self.relative_tail.levels[j-3], signal, candidates,
                                          probs, ranges, power)
                    if relative_probe is not None:
                        relative_probe(j, obs[sl], signal, indices[0], probs, ranges, power)
                    local = ((probs.exp()*candidates).sum(1).view(n, 3))*u
                    result.append((local, recovered))
                    start += n
                    continue
                base, restored, gate = recompute(
                    self.decide, obs[sl], refs, values, prior, power, features[sl],
                    scales[j][i:i+n].reshape(-1), j, support[start:start+n], 2*u*span)
                result.append(((2*base.reshape(-1, 3)-1)*u, (2*restored.reshape(-1, 3)-1)*u))
                gates.append(gate)
                start += n
        if start != len(support):
            raise ValueError('coordinate tree and received signal differ')
        local, restored = (torch.cat(parts) for parts in zip(*result))
        return local, restored, torch.cat(gates) if gates else restored.new_zeros(1)

    def forward(self, points, counts, geom, gains, db, seed, *, gain_counts=None, return_offsets=False,
                return_tree=False, relative_probe=None):
        if relative_probe is not None and (self.relative_tail is None or not return_tree or torch.is_grad_enabled()):
            raise ValueError('位移接收对照仅用于冻结权重的坐标树评估')
        if return_tree and return_offsets:
            raise ValueError('请选择一种位移返回格式')
        common = self.common(geom, gains, db, seed, gain_counts=gain_counts)
        return self.decode_coordinates(points, counts, geom, db, seed, common, return_offsets=return_offsets,
                                       return_tree=return_tree, relative_probe=relative_probe)

    def decode_coordinates(self, points, counts, geom, db, seed, common, *, return_offsets=False,
                           return_tree=False, relative_probe=None):
        frame, received, power, pilot_power, fields = common
        centers, high = self.upper(points, counts, geom, frame, power, db, seed)
        if len(points) == 1:
            # The sole leaf is the root itself. There is no displacement or range stream.
            fields.update(**high, lower=0, range_refinement=0, range_third=0,
                          detail_round_2=0, detail_round_3=0)
            zero = centers.new_zeros(())
            result = ReceptionResult(centers, frame, received, power, pilot_power, fields,
                                     centers, zero, zero)
            if return_tree:
                raise ValueError('单点场景没有相对位移')
            return (result, torch.zeros_like(centers)) if return_offsets else result
        truth = [torch.as_tensor(t, device=frame.device, dtype=torch.float32)
                 for t in analyze(points, counts)[:8]]
        vector = None
        if self.vector is not None and any(len(band) for band in truth[:3]):
            vector = self.vector.transmit(truth[:3], counts, geom.span.to(frame), db)
        wire = detail_wave(self.net, self.ranges, truth, counts, db, seed+16,
                           vector_first=None if vector is None else vector[0])
        fine = supplement_wave(self.scale, truth, counts, 3, db, seed+40)
        msg = range_wave(self.third, truth, counts, db, seed+48)
        extra = detail_waves(self.net, self.heads, truth, counts, db, seed+100000000, (1,)*8,
                             cooperation=self.cooperation, vector_extra=None if vector is None else vector[1:],
                             relative_tail=self.relative_tail)
        fields.update(**high, lower=len(wire), range_refinement=len(fine), range_third=len(msg),
                      detail_round_2=len(extra[0]), detail_round_3=len(extra[1]))
        logs = self.scales(wire, counts, fine, msg, power)
        bins = None
        if self.relative_tail is not None:
            logs, bins = logs
        rows, weights = leaf_paths(counts)
        rows, weights = rows.to(frame.device), weights.to(frame)
        support = footprint(rows, weights, sum(map(len, truth)))
        local, screened, gate = self.lower(wire, counts, extra, logs, power, frame[3:], support,
                                           bins=bins, relative_probe=relative_probe)
        groups, _ = tree_sizes(counts)
        owner = torch.as_tensor(np.repeat(np.arange(len(groups))//32, groups), device=frame.device)
        def offsets(parts):
            return (parts[rows]*weights[:, :, None]).sum(1)
        # Only supervision uses the original log ranges.
        targets = [normalize(truth[j], s)[1] for j, s, _, _ in unpack_details(wire, counts)]
        error = (torch.cat(logs)-torch.cat(targets)).square().mean()
        # 配对评估复用加中心之前的位移，避免从已经舍入的坐标反推位移。
        relative = offsets(screened)
        result = ReceptionResult(centers[owner]+relative, frame, received, power, pilot_power, fields,
                                 centers[owner]+offsets(local), error, gate.mean())
        if return_tree:
            lengths = tuple(map(len, truth))
            ratios = [torch.repeat_interleave(logs[j]-targets[j], s, dim=0, output_size=lengths[j])
                      for j, s, _, _ in unpack_details(wire, counts)]
            return result, OffsetTrace(centers[owner], rows, weights, screened, torch.cat(truth),
                                       torch.cat(ratios), lengths)
        return (result, relative) if return_offsets else result
