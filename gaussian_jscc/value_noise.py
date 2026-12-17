"""换档时按原始 Morton 行匹配独立 AWGN，仅供冻结通信链路的配对测量。"""
from contextlib import contextmanager
import math

import numpy as np
import torch

from .center_link import paired_slots
from .sibling_geometry import BLOCK
from .sibling_position_channel import tree_sizes


def stream_slots(ids, counts, levels):
    """同一层的子树互不相交，用首叶原行寻址。改变结构时不再按压紧后的偏移取噪声。"""
    blocks = np.flatnonzero(levels)
    if len(blocks) != len(counts) or counts.sum() != len(ids):
        raise ValueError('活动块与坐标树不一致')
    groups, _ = tree_sizes(counts)
    first = groups.cumsum()-groups
    roots = ids[first]
    centers = roots[::32]
    # 上层四个中心共享一页。差分按页内的顶层、左子树、右子树顺序打包。
    pages = np.arange(0, len(centers), 4)[:, None]
    detail = (pages+np.array([2, 1, 3])).ravel()
    sections = [centers[2::4][::32], centers[1::2][::32]]
    upper_range = np.concatenate(sections)
    slots = {0: centers[::4], 1: centers[detail[detail < len(centers)]]}
    for j in (2, 3, 6):
        slots[j] = upper_range
    for j in (4, 5, 7, 8, 12):
        slots[j] = centers
    gain = np.flatnonzero((np.arange(3) < levels[:, None]).ravel())
    for j in (33, 34, 37):
        slots[j] = gain
    for j in range(8):
        if j < 3:
            width = 2 << j
            nodes = np.concatenate([first[groups >= k+width]+k for k in range(0, 8, width)])
            leaves = ids[np.sort(nodes)]
            scales = blocks[counts >= width]
        else:
            half = 1 << (j-3)
            leaves = roots[:max(0, len(roots)-half):2*half]
            scales = leaves[::32]
        for offset in (16+2*j, 40+j, 48+j):
            slots[offset] = scales
        for offset in (17+2*j, 100000000+j, 100000008+j):
            slots[offset] = leaves
    return slots


class Coupling:
    """每种实发字段内部一对一取样。未出现在基准中的首叶使用独立随机流。"""

    def __init__(self, base, edited, capacity):
        self.index = {}
        lookup = np.full(max(capacity, 3*((capacity+BLOCK-1)//BLOCK)), -1, np.int64)
        shared = {}
        for offset, original in base.items():
            current = edited[offset]
            key = id(original), id(current)
            if key not in shared:
                if np.array_equal(original, current):
                    shared[key] = None
                else:
                    lookup[original] = np.arange(len(original))
                    index = lookup[current]
                    lookup[original] = -1
                    missing = index < 0
                    # 保留新节点在多种候选动作之间的一致噪声，同时与基准字段独立。
                    index[missing] = len(original)+current[missing]
                    extra = len(lookup) if missing.any() else 0
                    shared[key] = (len(original), extra, torch.from_numpy(index))
            self.index[offset] = shared[key]

    @contextmanager
    def draw(self, draw):
        def generate(x, seed, snr):
            gen = torch.Generator(device=x.device).manual_seed(seed)
            spec = self.index.get(seed-draw)
            std = math.sqrt(.5*10**(-snr/10.))
            if spec is None or not x.numel():
                return torch.randn(x.shape, generator=gen, device=x.device)*std
            n, extra, index = spec
            if not len(index) or x.numel() % len(index):
                raise ValueError(f'噪声槽与实发字段不一致，流 {seed-draw}')
            width = x.numel()//len(index)
            eps = torch.randn(n, width, generator=gen, device=x.device)
            if extra:
                gen.manual_seed(seed+(1 << 29))
                fresh = torch.randn(extra, width, generator=gen, device=x.device)
                eps = torch.cat((eps, fresh))
            return eps.index_select(0, index.to(x.device)).reshape(x.shape)*std

        token = paired_slots.set(generate)
        try:
            yield
        finally:
            paired_slots.reset(token)
