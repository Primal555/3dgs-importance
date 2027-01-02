"""冻住每份布局的发送信号，按原始高斯行生成独立噪声。验证仍走常规收发。"""
from dataclasses import replace
from copy import copy
from contextlib import nullcontext
import time

import numpy as np
import torch

from .allocation_distortion import _target_stats, ssim_map
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_exchange import group_ids, labels
from .context_keep import original_order
from .context_search_experiment import directional
from .displacement_evaluation import real_cost
from .online_geometry_scene import decoded_scene
from .online_geometry_training import load, write
from .pair_frame import source_order
from .priority_panels import DRAWS, camera_panels, consistency, expanded_candidates
from .progressive_allocation_codec import allocated_packet
from .value_experiment import save
from .value_noise import Coupling, stream_slots


# 限制主存回放时单次拷贝和噪声索引的大小。布局本身长期存放在普通主存。
REPLAY_CHUNK_BYTES = 32 * 2**20


def add_noise(packet, ids, noise, attr):
    """完整信道噪声先按原块行生成，再取本次传输的前缀。空尾部始终为零。"""
    signal = packet.received
    width = signal.shape[-1]
    if signal.is_cuda:
        mask = attr.symbol_mask(packet.tiers, width)
        values = signal + noise[ids, :width]
        return replace(packet, received=values.masked_fill_(~mask, 0.))

    # 直接写入收包缓冲区。切片只影响复制和索引，噪声仍由 start_draw 按原行号生成。
    values = torch.empty_like(signal, device=noise.device)
    rows = max(1, REPLAY_CHUNK_BYTES // (width * signal.element_size()))
    for start in range(0, len(signal), rows):
        part = slice(start, start + rows)
        dst = values[part]
        dst.copy_(signal[part], non_blocking=True)
        dst.add_(noise[ids[part], :width])
        dst.masked_fill_(~attr.symbol_mask(packet.tiers[part], width), 0.)
    return replace(packet, received=values)


class SenderCache:
    def __init__(self, scene, attr, batch, config, fields, base, memory):
        self.attr, self.scene, self.fields = attr, scene, fields
        self.device = attr.attr_mean.device
        self.batch, self.chunk = batch, config.attribute_batch
        self.shape = (*base.shape, attr.prefix_widths[int(base.max())])
        self.noise = attr.attr_mean.new_empty(self.shape)
        self.limit = memory
        self.packets = []
        self.ledgers = []
        self.slots = None
        self.align = []
        self.host = 0

    def append(self, q, *, clean=False, fields=None):
        original = original_order(self.scene, q)
        expected = self.fields if fields is None else fields
        if (AllocationUses(self.scene, original, 3).fields != expected
                or sum(expected.values()) != sum(self.fields.values())):
            raise ValueError('采集候选的成本不匹配')
        packet, direct = allocated_packet(self.scene, self.attr, original, 3, 10., 0, self.chunk,
                                          encode_batch=self.batch, attribute_noiseless=True, clean=clean)
        ids = source_order(q.flatten().numpy())[0]
        match = None
        if getattr(self.attr, 'allocation_protection', None):
            # 仅改变 q2/q3 也会改变块内配对顺序。坐标噪声按子树的原始首叶对齐。
            slots = stream_slots(ids, packet.counts, q.numpy().max(1))
            if self.slots is None:
                self.slots = slots
            else:
                match = Coupling(self.slots, slots, q.numel())
        ids = torch.as_tensor(ids, device=self.device)
        if not torch.equal(q.flatten()[ids.cpu()].to(self.device), packet.tiers):
            raise ValueError('配对噪声的原始行与收包行不一致')
        if torch.cuda.memory_allocated() > self.limit:
            # 一个场景同时保留 13 份布局，逐份锁页会让锁页申请随场景和布局数增长。
            packet = replace(packet, received=packet.received.cpu())
            self.host += 1
        self.packets.append((packet, ids, packet.gain_counts()))
        self.ledgers.append(expected)
        self.align.append(match)
        return direct

    def start_draw(self, draw):
        self.draw = draw
        rng = torch.Generator(device=self.device).manual_seed(draw+56)
        for part in self.noise.split(self.chunk):
            part.copy_(self.attr.transmit(torch.zeros_like(part), 10., generator=rng))

    def receive(self, model, index):
        tx, ids, counts = self.packets[index]
        packet = add_noise(tx, ids, self.noise.view(-1, self.shape[-1]), self.attr)
        align = self.align[index]
        with align.draw(self.draw) if align is not None else nullcontext():
            rx = model(packet.points, packet.counts, self.scene.geom, packet.gains,
                       10., self.draw, gain_counts=counts)
        if real_cost(packet, rx) != self.ledgers[index]:
            raise ValueError('实发开销与基础名单不符')
        return decoded_scene(self.attr, packet, rx, self.batch)

    def check_packet(self, q, index):
        """逐项核对当前噪声下原始编码与缓存重放的收包，隔离后续坐标解码的数值变化。"""
        p, _ = allocated_packet(self.scene, self.attr, original_order(self.scene, q), 3, 10.,
                                self.draw, self.chunk, encode_batch=self.batch)
        tx, ids, _ = self.packets[index]
        cached = add_noise(tx, ids, self.noise.flatten(0, 1), self.attr)
        if (p.attribute_uses != cached.attribute_uses or not np.array_equal(p.points, cached.points)
                or not np.array_equal(p.counts, cached.counts) or not torch.equal(p.tiers, cached.tiers)
                or not torch.equal(p.gains, cached.gains) or not torch.equal(p.received, cached.received)):
            raise ValueError('缓存收包与原编码的信号、行序或成本不一致')


class RenderTargets:
    """同一组训练相机共用源图和双精度 SSIM 统计。超过显存预算的目标驻留主存。"""
    def __init__(self, cameras, ref, device, objective, limit):
        self.degree, self.white_background = ref.degree, ref.white_background
        self.objective = objective
        self.rows = {}
        self.by_target = {}
        self.host = 0
        for cam in cameras:
            target = ref.get(cam, device)
            stats = _target_stats(target)
            if torch.cuda.memory_allocated() > limit:
                target = target.cpu()
                stats = tuple(z.cpu() for z in stats)
                self.host += 1
            self.rows[id(cam)] = target
            self.by_target[id(target)] = stats

    def get(self, cam, device):
        return self.rows[id(cam)]

    def to(self, device):
        """复制已计算的 SSIM 统计，源图与统计通过新张量的身份关联。"""
        result = copy(self)
        result.rows, result.by_target = {}, {}
        for key, old in self.rows.items():
            new = old.to(device)
            result.rows[key] = new
            result.by_target[id(new)] = tuple(t.to(device) for t in self.by_target[id(old)])
        result.host = sum(t.device.type == 'cpu' for t in result.rows.values())
        return result

    def components(self, image, target):
        stats = tuple(z.to(image.device, non_blocking=True) for z in self.by_target[id(target)])
        target = target.to(image.device, non_blocking=True)
        mse = (image.double()-target.double()).square().mean()
        error = (1-ssim_map(image, target, stats).mean()).clamp_min(0)
        return torch.stack((mse, error))

    def combine(self, values):
        return self.objective.combine(values)


def checked_record(path, meta, ix):
    row = load(path)
    if (row['meta'] != meta or not torch.equal(row['ix'], ix) or row['gain'].shape != (len(ix),)
            or not row['gain'].isfinite().all()):
        raise ValueError(f'缓存的配对监督与实验条件不符 {path}')
    return row['gain']


TOLERANCE = .005


def relative_error(new, old):
    return float((new-old).norm()/old.norm().clamp_min(1.e-20))


def check_repeat(new, old):
    """渲染梯度的并行累加允许微小浮点差。"""
    relative = relative_error(new, old)
    if not relative < TOLERANCE:
        raise ValueError(f'缓存与原训练的梯度差异过大 {relative}')
    return relative


def resident_limit(fraction):
    # 场景切换后，PyTorch 仍可能持有上一场景的空闲显存。这部分可用于当前缓存。
    free, total = torch.cuda.mem_get_info()
    reusable = torch.cuda.memory_reserved()
    return min(int(total*fraction), free+reusable) - 3300*2**20


@torch.no_grad()
def collect_panels(scene, model, attr, config, objective, base, score, fields, folder, seed, batch,
                   radius, initial, previous, fraction):
    names, draws = initial
    panels = camera_panels(scene, seed, names)
    options = list(expanded_candidates(base, score, seed, radius))
    origin = previous/scene.name
    pair = torch.cat([ix for _, ix in options])
    r, lo, hi, head = pair.T
    gap = score[r, lo]-score[r, hi]
    hashes = [tier_hash(q) for q, _ in options]
    base_hash = tier_hash(base)
    groups = [group_ids(base, q) for q, _ in options]
    # 保留收包、解码、掩码反传与栅格化工作区，超出常驻限额的布局转存到主存。
    limit = resident_limit(fraction)
    sender = None
    timing = dict(pairs=len(pair), layouts=len(options), unique_points=int(torch.unique(
        r[:, None]*base.size(1)+pair[:, 1:3]).numel()))
    print(scene.name, 'expanded', timing, 'cache limit MiB', limit//2**20, flush=True)
    gains = []
    reuse = True
    for v, views in enumerate(panels):
        targets = None
        for rep in range(DRAWS):
            step = v*DRAWS+rep
            draw = draws[0]+8192*step
            if step < len(draws) and draw != draws[step]:
                raise ValueError('原始配对种子不匹配')
            before = None
            chunks = []
            for j, ((q, ix), ids) in enumerate(zip(options, groups)):
                path = folder/f'panel_{v}_{rep}_{j:02d}.pt'
                meta = dict(draw=draw, views=views, base=base_hash, candidate=hashes[j], fields=fields)
                old = origin/f'draw_{step}_option_{j}.pt' if reuse and step < len(draws) and j < 4 else None
                # 复算第一份作工程校验，其余完全相同的历史监督直接只读复用。
                if old is not None and (step or j):
                    chunks.append(checked_record(old, meta, ix))
                    continue
                if not path.exists():
                    if sender is None:
                        begin = time.monotonic()
                        sender = SenderCache(scene, attr, batch, config, fields, base, limit)
                        sender.append(base)
                        for alt, _ in options:
                            sender.append(alt)
                        print(scene.name, 'encoded', len(sender.packets), 'host', sender.host, 'seconds',
                              round(time.monotonic()-begin, 2), flush=True)
                    if targets is None:
                        lookup, ref = scene.views(selected=views)
                        cameras = [lookup[n] for n in views]
                        targets = RenderTargets(cameras, ref, sender.device, objective, limit)
                        print(scene.name, 'panel', v+1, 'host targets', targets.host, 'resident MiB',
                              torch.cuda.memory_allocated()//2**20, flush=True)
                        del lookup
                    begin = time.monotonic()
                    if before is None:
                        sender.start_draw(draw)
                        before = sender.receive(model, 0)
                    after = sender.receive(model, j+1)
                    delta = directional(before, after, ids, 2*len(base), cameras, targets, targets, clean=False)
                    gain = labels(delta[None])[0, :, 1]
                    if gain[~(base != q).any(1)].count_nonzero():
                        raise ValueError('未干预的块出现收益标签')
                    selected = gain[ix[:, 0]]
                    seconds = time.monotonic()-begin
                    repeat = paired = None
                    if old is not None:
                        repeat = relative_error(selected, checked_record(old, meta, ix))
                        print(scene.name, 'repeat relative error', repeat, flush=True)
                        if not repeat < TOLERANCE:
                            # 历史记录漂移时，逐项校验收包，再固定两份解码点云核对原渲染和缓存渲染。
                            # 两项均通过才允许继续，本场景全部重新采集。
                            sender.check_packet(base, 0)
                            sender.check_packet(q, j+1)
                            direct = directional(before, after, ids, 2*len(base), cameras, ref, objective,
                                                 clean=False)
                            paired = check_repeat(selected, labels(direct[None])[0, ix[:, 0], 1])
                            print(scene.name, 'matched packets, paired relative error', paired,
                                  'recollecting all draws', flush=True)
                    del after
                    save(path, dict(meta=meta, ix=ix, gain=selected, seconds=seconds, repeat=repeat, paired=paired))
                    print(scene.name, 'draw', step+1, 'option', j+1, 'seconds', round(seconds, 2),
                          'peak MiB', torch.cuda.max_memory_allocated()//2**20, flush=True)
                chunks.append(checked_record(path, meta, ix))
                if not step and not j:
                    first = load(path)
                    reuse = first['repeat'] < TOLERANCE
                    if not reuse and not (first.get('paired') is not None and first['paired'] < TOLERANCE):
                        raise ValueError('历史配对差异过大，缺少同次收包与渲染验证')
            del before
            gains.append(torch.cat(chunks))
        del targets
        write(folder/f'panel_{v}.json', dict(views=views, draws=[draws[0]+8192*(v*DRAWS+i)
                                                              for i in range(DRAWS)], **timing))
    gain = torch.stack(gains, 1)
    stats = consistency(gain, head, gap, radius)
    write(folder/'training.json', dict(views=sum(panels, []), draws=gain.size(1), **timing, **stats))
    print(scene.name, 'repeatability', stats, flush=True)
    return pair, gap, head, gain
