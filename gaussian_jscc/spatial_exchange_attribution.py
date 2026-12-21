"""第一次接收空间交互的配对回放。切换边上的试次配对，始终固定接收点自己的观测。"""
from itertools import product
import math

import torch

from .pointnet_context import gather
from .semantic_attribute_codec import reuse_decoder_geometry
from .spatial_noise_paths import Receiver, pack, raw, trial_order


ARMS = tuple(f'path_{s}{f}{m}' for s, f, m in product(range(2), repeat=3)) + ('keys', 'values')


def contribution(values):
    """两组全因子实验分别按全部切换顺序的平均边际变化分摊交互项。"""
    first, last = values['path_000'], values['path_111']
    gap = last-first
    key = .5*((values['keys']-first)+(last-values['values']))
    result = dict(gap=gap, keys=key, values=gap-key)
    for i, name in enumerate(('skip', 'feature', 'modulation')):
        bit = 4 >> i
        result[name] = sum((values[f'path_{j|bit:03b}']-values[f'path_{j:03b}']) /
                           (3*math.comb(2, j.bit_count())) for j in range(8) if not j & bit)
    return result


def first_block(r, wire, perm):
    """0 沿用各邻居自己的试次，1 让邻居与读它的点来自同一试次。两种方式各自保持边缘分布。"""
    decoder = r.attr.decoders[0]
    if decoder.own_skip:
        raise ValueError('直连重构后不再具备原版的三条路径')
    exchange = decoder.exchange[0]
    graph = r.graph
    n = len(r.q)//r.trials
    rows = perm*n + torch.arange(len(r.q), device=perm.device)[:, None] % n
    cols = torch.arange(r.q.size(1), device=perm.device)
    gain = r.scales[:, None, :1]
    x = torch.cat((wire[..., :r.attr.prefix_widths[1]]*gain, gain.log2().expand(*r.q.shape, 1)), -1)
    cond = decoder.snr(x.new_full((*r.q.shape, 1), .5))
    hidden = decoder.blocks[0](decoder.input(x)+cond, cond)
    h = hidden[rows, cols]
    # 对同一接收点，自身查询、直接观测、尺度与位置始终固定。仅改变邻居的键和值。
    all_nodes = exchange.local(hidden)
    nodes = all_nodes[rows, cols]
    q = exchange.query(nodes)
    key, value = exchange.key(all_nodes), exchange.value(all_nodes)
    valid = graph.valid & (r.q > 0)[..., None]
    position = exchange.geometry(graph.position).squeeze(-1)

    def edges(tensor, matched):
        if matched:
            return tensor[rows[..., None], graph.ids]
        return gather(tensor[rows, cols], graph.ids)

    def attention(matched):
        score = (q[:, :, None]*edges(key, matched)).sum(-1)/math.sqrt(q.size(-1))
        return (score+position).masked_fill(~valid, torch.finfo(score.dtype).min).softmax(-1)*valid

    def updates(weights, values):
        diff = (weights[..., None]*values).sum(2)-value[rows, cols]
        joint = torch.cat((nodes, diff, exchange.snr(cond)), -1)
        return exchange.fuse(joint).tanh().masked_fill(~valid.any(-1, keepdim=True), 0.).chunk(2, -1)

    a, b = attention(False), attention(True)
    u, v = edges(value, False), edges(value, True)
    features, mods = zip(updates(a, u), updates(b, v))
    block = decoder.blocks[1]
    outputs = {}
    for f, m in product(range(2), repeat=2):
        y = block(h+features[f], cond+mods[m])
        for s in range(2):
            outputs[f'path_{s}{f}{m}'] = y if s == f else y+(features[s]-features[f])
    for label, (feature, modulation) in (('keys', updates(b, u)), ('values', updates(a, v))):
        outputs[label] = block(h+feature, cond+modulation)
    return wire[rows, cols], outputs


def attribute_batch(attr, geom, power, q, xyz, scales, live, observed, orders, rows, samples):
    trials = len(observed)
    z = torch.cat([pack(t[rows], live) for t in observed])
    r = Receiver(attr, q, xyz, scales, power, trials)
    ids = torch.arange(trials, device=z.device).repeat_interleave(len(q))[:, None].expand_as(r.q)

    def save(key, f):
        if key not in samples:
            samples[key] = torch.empty(trials, len(observed[0]), f.size(-1), device='cpu', dtype=f.dtype)
        samples[key][:, rows].copy_(raw(attr, geom, f, live, trials))

    with reuse_decoder_geometry(attr.semantic):
        ref = r.trace(z)
        save('natural', ref['semantic'])
        for i, order in enumerate(orders):
            perm = trial_order(live, order[:, rows])
            wire, outputs = first_block(r, ref['wire'], perm)
            for name, hidden in outputs.items():
                y = r.replay(dict(wire=wire, q1_exchange1=hidden), 'q1_exchange1', ids)
                if rows.start == 0 and name in ('path_000', 'path_111'):
                    cut = 'wire' if name == 'path_000' else 'q1_exchange1'
                    torch.testing.assert_close(y, r.replay(ref, cut, perm), atol=1.e-5, rtol=1.e-5)
                save((name, i), y)
    return ARMS
