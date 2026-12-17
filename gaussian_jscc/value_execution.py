"""冻结编解码器上的局部发送、整包坐标传输和按接收输入复用的真实换档。"""
from collections import Counter, OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .allocation_distortion import _target_stats, ssim_map
from .context_allocation_cost import AllocationUses
from .context_keep import original_order
from .context_keep_experiment import photo
from .data import to_features, to_raw
from .displacement_evaluation import real_cost
from .online_geometry_scene import Packet, decoded_scene
from .pair_frame import source_order
from .position_delivery import delivered_positions
from .rendering import render
from .sibling_geometry import BLOCK
from .value_noise import Coupling, stream_slots


@dataclass
class Layout:
    ids: np.ndarray
    active: np.ndarray
    counts: np.ndarray
    levels: np.ndarray
    slots: dict

    @classmethod
    def from_plan(cls, q, base=None, block=None):
        labels = q.numpy()
        levels = labels.max(1)
        if base is None:
            ids, active, counts = source_order(labels.ravel())
        else:
            # source_order 的 32 点排序从每个原始块重新开始。
            changed = source_order(labels[block])[0]+block*BLOCK
            sizes = np.count_nonzero(labels, axis=1)
            active = np.flatnonzero(sizes)
            counts = sizes[active]
            start = int(sizes[:block].sum())
            old_n = int(base.counts[base.active == block].sum())
            ids = np.concatenate((base.ids[:start], changed, base.ids[start+old_n:]))
        if not len(ids):
            raise ValueError('换档后无可交付高斯')
        return cls(ids, active, counts, levels, stream_slots(ids, counts, levels))


class Views:
    def __init__(self, cameras, ref, device):
        self.ref = ref
        self.rows = []
        for cam in cameras:
            target = ref.get(cam, device)
            self.rows.append((cam, target, photo(cam, device), _target_stats(target)))

    def image(self, raw, cam):
        return render(raw, cam, self.ref.degree, self.ref.white_background)

    def direct(self, raw):
        return torch.stack([(self.image(raw, cam).double()-pic.double()).square().mean()
                            for cam, _, pic, _ in self.rows]).mean()

    def distortion(self, raw, clean):
        parts = []
        for cam, target, _, stats in self.rows:
            image = self.image(raw, cam)
            mse = (image.double()-target.double()).square().mean()
            structure = (1-ssim_map(image, target, stats).mean()).clamp_min(0)
            parts.append(torch.stack((mse, structure, clean)))
        return torch.stack(parts).mean(0).cpu()


def changed_blocks(cache, rx, layout, changed, device):
    """按原块、原行逐项比较。任一实际输入改变时整块重解，覆盖反向依赖和重选邻居。"""
    if (cache.sigma != np.float32(math.sqrt(rx.power*.5)) or
            not torch.equal(cache.frame, rx.frame) or cache.gains.shape[1] != rx.gains.shape[1]):
        return np.ones(len(layout.active), dtype=bool)
    ids = torch.as_tensor(layout.ids, device=device)
    different = (cache.unit[ids] != rx.unit).any(1)
    dirty = torch.zeros(len(cache.gains), device=device, dtype=torch.int32)
    dirty.scatter_reduce_(0, ids//BLOCK, different.int(), 'amax', include_self=True)
    if changed is not None:
        dirty[changed] = True
    active = torch.as_tensor(layout.active, device=device)
    return (dirty[active].bool() | (cache.gains[active] != rx.gains).any(1)).cpu().numpy()


class ProbeBatch:
    """每轮共享基准包和每次噪声下的接收结果。模型固定，查询只能改变一个原始块。"""

    @torch.no_grad()
    def __init__(self, model, attr, scene, q, draws, batch, cameras, ref, *, decode_batch=96):
        self.model, self.attr, self.scene = model, attr, scene
        self.q, self.batch, self.draws = q, batch, draws
        self.decode_batch = decode_batch
        self.device = device = attr.attr_mean.device
        self.layout = Layout.from_plan(q)
        self.views = Views(cameras, ref, device)
        self.stats = Counter()
        self.receivers, self.losses, self.clean = {}, {}, {}
        # 重开同一批点后，q1/q2/q3 之间共享接收输入的块可直接复用。
        self.variants = OrderedDict()
        self.variant_block = None
        self.plan = q.to(device)
        attr.set_scene_geometry(scene.geom)
        f, _ = to_features(scene.raw.to(device), scene.geom, attr)
        self.features = F.pad(f, (0, 0, 0, q.numel()-len(f))).view(*q.shape, -1)
        self.codes = f.new_zeros(*q.shape, attr.prefix_widths[3])
        self.scales = f.new_ones(len(q), 3)
        self.direct = f.new_zeros(*q.shape, scene.raw.shape[1])
        self.latents = f.new_empty(*q.shape, 128)
        self.noises = {}
        for draw in draws:
            # 与 allocated_packet 保持相同的原始高斯槽、批量和随机数调用顺序。
            g = torch.Generator(device=device).manual_seed(draw+56)
            eps = torch.empty_like(self.codes)
            for chunk in eps.split(batch):
                chunk.copy_(attr.transmit(torch.zeros_like(chunk), 10., generator=g))
            self.noises[draw] = eps.flatten(0, 1)
        for start in range(0, len(q), batch):
            sl = slice(start, start+batch)
            code, gain, direct, y = self.encode(sl, self.plan[sl], True)
            self.codes[sl], self.scales[sl], self.direct[sl], self.latents[sl] = code, gain, direct, y
        self.base_direct = self.direct[self.plan > 0]
        self.clean[()] = self.views.direct(self.base_direct)

    def encode(self, sl, plan, refresh):
        attr = self.attr
        attr.set_scene_geometry(self.scene.geom)
        f = self.features[sl]
        live = plan > 0
        y = attr.semantic.encode(f, live) if refresh else self.latents[sl]
        xyz = delivered_positions(f[..., :3], plan, attr.cfg)
        z, gains = attr.encode(y, plan, 10., first_block=sl.start, xyz=xyz)
        direct = None
        if refresh:
            direct = f.new_zeros(*plan.shape, self.scene.raw.shape[1])
            if live.any():
                decoded = attr.semantic.decode(y, live, xyz)
                direct[live] = to_raw(decoded[live], self.scene.geom, attr)
        return (F.pad(z, (0, self.codes.size(-1)-z.size(-1))),
                F.pad(gains, (0, 3-gains.size(1)), value=1.), direct, y)

    def prepare(self, q, block):
        layout = self.layout if block is None else Layout.from_plan(q, self.layout, block)
        ids = torch.as_tensor(layout.ids, device=self.device)
        tiers = q.flatten()[layout.ids].to(self.device)
        code = self.codes.flatten(0, 1)[ids]
        gains = self.scales[layout.active]
        clean = self.clean[()]
        if block is not None:
            start = block//self.batch*self.batch
            sl = slice(start, start+self.batch)
            i = block-start
            plan = q[sl].to(self.device)
            kept = q[block] > 0
            refresh = not torch.equal(kept, self.q[block] > 0)
            key = (block, kept.numpy().tobytes()) if refresh else ()
            z, scale, direct, _ = self.encode(sl, plan, refresh)
            if kept.any():
                ix = int(layout.active.searchsorted(block))
                p = int(layout.counts[:ix].sum())
                rows = slice(p, p+layout.counts[ix])
                code[rows] = z[i, ids[rows] % BLOCK]
                gains[ix] = scale[i]
            if key not in self.clean:
                raw = self.direct.clone()
                raw[block] = direct[i]
                self.clean[key] = self.views.direct(raw[q.to(self.device) > 0])
            clean = self.clean[key]
        highest = int(layout.levels.max())
        width = self.attr.prefix_widths[highest]
        fields = AllocationUses(self.scene, original_order(self.scene, q), 3).fields
        mask = self.attr.symbol_mask(tiers, width)
        attr_uses = int(mask.sum())//2
        packet = Packet(self.scene.grid[layout.ids]/65535., layout.counts, gains[:, :highest],
                        tiers, None, attr_uses)
        align = Coupling(self.layout.slots, layout.slots, q.numel()) if block is not None else None
        return layout, ids, packet, code[:, :width], mask, align, fields, clean

    def receive(self, p, rx, layout, draw, block, ids):
        cache = self.receivers.get(draw)
        dirty = np.ones(len(p.counts), bool)
        variant_key = None
        if cache is not None and self.attr.symbol_power is None:
            dirty = changed_blocks(cache, rx, layout, block, self.device)
            if block is not None:
                if self.variant_block != block:
                    self.variants.clear()
                    self.variant_block = block
                active_ids = layout.ids[(layout.ids//BLOCK) == block]
                # 用原始行索引表示保留名单，包内按档位重排不会破坏命中。
                variant_key = (draw, np.sort(active_ids).tobytes())
                alternate = self.variants.get(variant_key)
                if alternate is not None:
                    other = changed_blocks(alternate, rx, layout, block, self.device)
                    if other.sum() < dirty.sum():
                        self.stats['extra_reused_blocks'] += int(dirty.sum()-other.sum())
                        cache, dirty = alternate, other
        self.stats['blocks'] += len(dirty)
        self.stats['decoded'] += int(dirty.sum())
        if dirty.all():
            raw = decoded_scene(self.attr, p, rx, self.decode_batch)
        else:
            raw = cache.raw[ids]
            if dirty.any():
                take = torch.as_tensor(np.repeat(dirty, p.counts), device=self.device)
                part = SimpleNamespace(counts=p.counts[dirty], tiers=p.tiers[take], received=p.received[take])
                sub = SimpleNamespace(frame=rx.frame, power=rx.power, unit=rx.unit[take], gains=rx.gains[dirty])
                raw[take] = decoded_scene(self.attr, part, sub, self.decode_batch)
        if block is None or variant_key is not None:
            def expand(x, size, where):
                out = x.new_zeros(size, x.shape[1])
                out[where] = x
                return out
            result = SimpleNamespace(
                unit=expand(rx.unit, self.q.numel(), ids), frame=rx.frame,
                gains=expand(rx.gains, len(self.q), layout.active), raw=expand(raw, self.q.numel(), ids),
                sigma=np.float32(math.sqrt(rx.power*.5)))
            if block is None:
                self.receivers[draw] = result
            else:
                self.variants[variant_key] = result
                self.variants.move_to_end(variant_key)
                while len(self.variants) > 2*len(self.draws):
                    self.variants.popitem(last=False)
        return raw

    @torch.no_grad()
    def measure(self, q, *, prime=False):
        changed = (self.q != q).any(1).nonzero().flatten()
        if len(changed) > 1:
            raise ValueError('一次干预只能改变同一个空间块')
        block = int(changed[0]) if len(changed) else None
        key = (block, q[block].numpy().tobytes()) if block is not None else ()
        if not prime and key in self.losses:
            return self.losses[key]
        layout, ids, p, code, mask, align, fields, clean = self.prepare(q, block)
        losses = []
        for draw in self.draws:
            p.received = (code+self.noises[draw][ids, :code.size(1)]).masked_fill_(~mask, 0.)
            with align.draw(draw) if align is not None else nullcontext():
                rx = self.model(p.points, p.counts, self.scene.geom, p.gains, 10., draw,
                                gain_counts=p.gain_counts())
            if real_cost(p, rx) != fields:
                raise ValueError('换档候选整包复信道使用次数不一致')
            raw = self.receive(p, rx, layout, draw, block, ids)
            losses.append(self.views.distortion(raw, clean))
            if prime and len(losses) == 1:
                actual = raw, self.base_direct
            self.stats['deliveries'] += 1
        self.losses[key] = torch.stack(losses), sum(fields.values())
        self.stats['clean_evaluations'] = len(self.clean)
        return actual if prime else self.losses[key]
