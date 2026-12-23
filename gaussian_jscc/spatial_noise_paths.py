"""冻结属性接收端，追踪单点扰动并在不同接收阶段重排独立噪声试次。"""
from contextlib import ExitStack
import math

import torch

from .attribute_neighborhood import neighborhood, received_context
from .context_wire_calibration import check_endpoint
from .data import to_raw
from .pointnet_context import gather
from .semantic_attribute_codec import shape_opacity_errors


HOPS = ('self', 'direct', 'two_hop', 'further')


def pack(values, live):
    x = values.new_zeros(*live.shape, values.shape[-1])
    x[live] = values
    return x


def trial_order(live, packed):
    trials = len(packed)
    identity = torch.arange(trials, device=live.device)[:, None, None]
    order = identity.expand(trials, *live.shape).clone()
    order[:, live] = packed
    return order.flatten(0, 1)


def raw(attr, geom, f, live, trials):
    return to_raw(f[live.repeat(trials, 1)], geom, attr).view(trials, -1, f.size(-1))


def hop_masks(graph, live, selected):
    """有向边按信息流计数。直接邻居是读取了被扰动点的接收者。"""
    def readers(points):
        return (graph.valid & gather(points, graph.ids)).any(-1)

    valid = live & selected.any(1, keepdim=True)
    direct = readers(selected) & valid & ~selected
    two = readers(direct) & valid & ~(selected | direct)
    return torch.stack((selected, direct, two, valid & ~(selected | direct | two)), -1)


def select_queries(q, graph, mass, dc, random, *, mixed):
    """每块只改变一个点。低档和高档对照只使用同时保有两档的块。"""
    live = q > 0

    def pick(score, valid):
        idx = score.masked_fill(~valid, -torch.inf).argmax(1, keepdim=True)
        return torch.zeros_like(live).scatter_(1, idx, True) & valid

    contrast = (gather(dc, graph.ids)-dc[:, :, None]).square().mean(-1)
    jump = contrast.masked_fill(~graph.valid, 0).amax(-1)
    cohorts = dict(random=pick(random, live),
                   popular=pick(mass, live & (mass > 0)),
                   boundary=pick(jump, live & (jump > 0)))
    if mixed:
        both = (q == 1).any(1, keepdim=True) & (q == 2).any(1, keepdim=True)
        cohorts.update(low=pick(random, both & (q == 1)), high=pick(random, both & (q == 2)))
    return cohorts


def watch(stack, layer, record, key):
    def save(module, args, value):
        record[key] = value
    stack.callback(layer.register_forward_hook(save).remove)


class Receiver:
    """一批等布局的收包。试次沿批次维拼接，每次独立接收的块顺序相同。"""
    def __init__(self, attr, q, xyz, scales, power, trials):
        check_endpoint(attr)
        cfg = attr.layer_config
        if (not cfg.spatial_content or cfg.spatial_variant not in ('base', 'own_skip', 'surface', 'split')
                or cfg.message_mode != 'scalar12'
                or cfg.spatial_prefix or scales.size(1) not in (1, 2)):
            raise ValueError('需要支持逐层回放的内部空间交互 q1 或 q2 存档')
        self.attr, self.trials = attr, trials
        self.sigma = math.sqrt(power*.5)
        self.q = q.repeat(trials, 1)
        self.scales = scales.repeat(trials, 1)
        self.xyz = xyz.repeat(trials, 1, 1)
        self.graph = neighborhood(attr.neighbor, self.xyz, self.q > 0)
        self.last = scales.size(1)

    def attention_mass(self, clean, tier=1):
        """以干净码字固定选点，统计指定档第一次内部交互的注意力列和。"""
        weights = self.attention_weights(clean, tier)
        return weights.new_zeros(self.q.shape).scatter_add_(1, self.graph.ids.flatten(1), weights.flatten(1))

    def attention_weights(self, clean, tier=1):
        if not 1 <= tier <= self.last:
            raise ValueError('指定的增量段未收到')
        clean = self.attr.undo_protection(clean)
        states = []
        for i in range(1, tier):
            states.append(self.advance(i, clean, states))
        module = self.attr.decoders[tier-1].exchange[0]
        parts = {}
        with ExitStack() as stack:
            for name in ('query', 'key'):
                watch(stack, getattr(module, name), parts, name)
            self.advance(tier, clean, states)
        query = parts['query']
        scores = (query[:, :, None]*gather(parts['key'], self.graph.ids)).sum(-1)/math.sqrt(query.size(-1))
        scores = scores + module.geometry_bias(self.graph)
        valid = self.graph.valid & (self.q >= tier)[..., None]
        return scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1)*valid

    def wire(self, z):
        z = self.attr.undo_protection(z)
        return self.attr.wire_repair(self.attr, z, self.scales, self.q, self.xyz, self.sigma,
                                     None, None, graph=self.graph)

    def advance(self, tier, wire, states):
        before = states[-1] if states else wire.new_zeros(*self.q.shape, self.attr.cfg.latent_dim)
        return self.attr.advance(tier, wire, self.scales, before, self.q >= tier, 10.,
                                 graph=self.graph, noise_std=self.sigma)

    def context(self, states):
        return received_context(self.attr.attribute_context, states, self.q, self.graph, self.sigma)

    def decode(self, latent):
        return self.attr.semantic.decode(latent, self.q > 0, self.xyz)

    def trace(self, z):
        """空间交互后的残差块是逐点运算，记录其输出可同时保留特征与调制量的作用。"""
        wire = self.wire(z)
        record = dict(observed=z, wire=wire)
        states = []
        for tier in range(1, self.last+1):
            with ExitStack() as stack:
                for i in (1, 2):
                    watch(stack, self.attr.decoders[tier-1].blocks[i], record, f'q{tier}_exchange{i}')
                states.append(self.advance(tier, wire, states))
            record[f'q{tier}_core'] = states[-1]
        record['context'] = self.context(states)
        record['semantic'] = self.decode(record['context'])
        return record

    def cuts(self):
        layers = [f'q{j}_exchange{i}' for j in range(1, self.last+1) for i in (1, 2)]
        return ('observed', 'wire', *layers, 'context', 'semantic')

    def replay(self, record, cut, perm):
        """每个切点仅重排一次。所有跨越切点的同点状态共享同一个试次索引。"""
        if cut not in self.cuts() or perm.shape != self.q.shape:
            raise ValueError('无效的接收切点或重排索引')
        rows = torch.arange(len(self.q), device=self.q.device)
        ids = (perm*(len(rows)//self.trials) + (rows % (len(rows)//self.trials))[:, None])
        cols = torch.arange(self.q.size(1), device=ids.device)

        def shuffled(name):
            return record[name][ids, cols]

        if cut == 'semantic':
            return shuffled(cut)
        if cut == 'context':
            return self.decode(shuffled(cut))
        wire = self.wire(shuffled('observed')) if cut == 'observed' else shuffled('wire')
        states = []
        for tier in range(1, self.last+1):
            key = f'q{tier}_exchange1'
            if cut == key:
                # 继承第一轮交互后的逐点状态。低档邻居、残差跳连都读取同次重排的前缀。
                decoder = self.attr.decoders[tier-1]
                hidden = shuffled(key)
                condition = decoder.snr(hidden.new_full((*self.q.shape, 1), .5))
                previous = states[-1] if states else hidden.new_zeros(*self.q.shape, self.attr.cfg.latent_dim)
                active = self.q >= tier
                h, local = decoder.exchange[1](hidden, condition, self.graph, active, previous)
                delta = decoder.readout(decoder.blocks[2](h, local))
                state = previous + delta.masked_fill(~active[..., None], 0)
            elif cut == f'q{tier}_exchange2' or (tier == 1 and cut.startswith('q2_')):
                # 第二次交互之后直到该档 core 都是逐点运算，与按点重排可交换。
                state = shuffled(f'q{tier}_core')
            else:
                state = self.advance(tier, wire, states)
            states.append(state)
        return self.decode(self.context(states))


def perturbation_stats(base, changed, receiver, hops, geom):
    """每个阶段分别累加各点的通道平均平方变化量。仅比较同一阶段内的传播比例。"""
    q = receiver.q
    errors = {name: (first-changed[name]).square().mean(-1) for name, first in base.items()}
    a, b = [to_raw(x['semantic'].flatten(0, 1), geom, receiver.attr) for x in (base, changed)]
    physical = shape_opacity_errors(a, b)
    physical.update(dc=(a[:, 11:14]-b[:, 11:14]).square().mean(-1),
                    sh=(a[:, 14:]-b[:, 14:]).square().mean(-1))
    errors.update({k: v.reshape_as(q) for k, v in physical.items()})
    output = {}
    for name, value in errors.items():
        eligible = hops
        if '_exchange' in name:
            # q2 层中未升档的点只作为前缀来源，不把未使用的隐藏状态计入传播。
            eligible = hops & (q >= int(name[1]))[..., None]
        masks = dict(zip(HOPS, eligible.unbind(-1)))
        if receiver.last == 2:
            peers = eligible[..., 1:].any(-1)
            masks.update(to_q1=peers & (q == 1), to_q2=peers & (q == 2))
        groups = torch.stack(list(masks.values()), -1)
        target = value[..., None].masked_fill(~groups, 0.)
        stats = torch.stack((target, groups, target > 0), -1)
        output[name] = stats.reshape(receiver.trials, -1, len(masks), 3).sum(1, dtype=torch.float64)
    return output
