"""冻住每份布局的发送信号，按原始高斯行生成独立噪声。验证仍走常规收发。"""
from dataclasses import replace
import time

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


def add_noise(packet, ids, noise, attr):
    """完整信道噪声先按原块行生成，再取本次传输的前缀。空尾部始终为零。"""
    width = packet.received.shape[-1]
    mask = attr.symbol_mask(packet.tiers, width)
    values = packet.received.to(noise.device, non_blocking=True)+noise[ids, :width]
    return replace(packet, received=values.masked_fill_(~mask, 0.))


class SenderCache:
    def __init__(self, scene, attr, batch, config, fields, base, memory):
        self.attr, self.scene, self.fields = attr, scene, fields
        self.device = attr.attr_mean.device
        self.batch, self.chunk = batch, config.attribute_batch
        self.shape = (*base.shape, attr.prefix_widths[int(base.max())])
        self.noise = attr.attr_mean.new_empty(self.shape)
        self.limit = memory
        self.packets = []
        self.host = 0

    def append(self, q):
        original = original_order(self.scene, q)
        if AllocationUses(self.scene, original, 3).fields != self.fields:
            raise ValueError('采集候选的成本不匹配')
        packet, _ = allocated_packet(self.scene, self.attr, original, 3, 10., 0, self.chunk,
                                     encode_batch=self.batch, attribute_noiseless=True)
        ids = source_order(q.flatten().numpy())[0]
        ids = torch.as_tensor(ids, device=self.device)
        if not torch.equal(q.flatten()[ids.cpu()].to(self.device), packet.tiers):
            raise ValueError('配对噪声的原始行与收包行不一致')
        if torch.cuda.memory_allocated() > self.limit:
            packet = replace(packet, received=packet.received.cpu().pin_memory())
            self.host += 1
        self.packets.append((packet, ids, packet.gain_counts()))

    def start_draw(self, draw):
        self.draw = draw
        rng = torch.Generator(device=self.device).manual_seed(draw+56)
        for part in self.noise.split(self.chunk):
            part.copy_(self.attr.transmit(torch.zeros_like(part), 10., generator=rng))

    def receive(self, model, index):
        tx, ids, counts = self.packets[index]
        packet = add_noise(tx, ids, self.noise.view(-1, self.shape[-1]), self.attr)
        rx = model(packet.points, packet.counts, self.scene.geom, packet.gains,
                   10., self.draw, gain_counts=counts)
        if real_cost(packet, rx) != self.fields:
            raise ValueError('实发开销与基础名单不符')
        return decoded_scene(self.attr, packet, rx, self.batch)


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
                target = target.cpu().pin_memory()
                stats = tuple(z.cpu().pin_memory() for z in stats)
                self.host += 1
            self.rows[id(cam)] = target
            self.by_target[id(target)] = stats

    def get(self, cam, device):
        return self.rows[id(cam)]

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


def check_repeat(new, old):
    """同一布局与噪声对照旧实现。渲染梯度的并行累加允许微小浮点差。"""
    relative = float((new-old).norm()/old.norm().clamp_min(1.e-20))
    if not relative < .005:
        raise ValueError(f'缓存与原训练的梯度差异过大 {relative}')
    return relative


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
    free, total = torch.cuda.mem_get_info()
    # 保留收包、解码、掩码反传与栅格化工作区，布局超出常驻限额时复用锁页内存。
    limit = min(int(total*fraction), free+torch.cuda.memory_allocated()) - 3300*2**20
    sender = None
    timing = dict(pairs=len(pair), layouts=len(options), unique_points=int(torch.unique(
        r[:, None]*base.size(1)+pair[:, 1:3]).numel()))
    print(scene.name, 'expanded', timing, 'cache limit MiB', limit//2**20, flush=True)
    gains = []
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
                old = origin/f'draw_{step}_option_{j}.pt' if step < len(draws) and j < 4 else None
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
                        del lookup, ref
                    begin = time.monotonic()
                    if before is None:
                        sender.start_draw(draw)
                        before = sender.receive(model, 0)
                    after = sender.receive(model, j+1)
                    delta = directional(before, after, ids, 2*len(base), cameras, targets, targets, clean=False)
                    gain = labels(delta[None])[0, :, 1]
                    del after
                    if gain[~(base != q).any(1)].count_nonzero():
                        raise ValueError('未干预的块出现收益标签')
                    selected = gain[ix[:, 0]]
                    seconds = time.monotonic()-begin
                    repeat = None
                    if old is not None:
                        repeat = check_repeat(selected, checked_record(old, meta, ix))
                        print(scene.name, 'repeat relative error', repeat, flush=True)
                    save(path, dict(meta=meta, ix=ix, gain=selected, seconds=seconds, repeat=repeat))
                    print(scene.name, 'draw', step+1, 'option', j+1, 'seconds', round(seconds, 2),
                          'peak MiB', torch.cuda.max_memory_allocated()//2**20, flush=True)
                chunks.append(checked_record(path, meta, ix))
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
