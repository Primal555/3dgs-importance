"""Live mixed-tier layouts, frozen attribute link and streamed render gradients."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .center_full_render import digest
from .attribute_context_layout import sample_layout
from .center_link import noise
from .center_screen_experiment import read
from .data import Geometry, morton_order, read_ply, to_features, to_raw
from .pair_frame import source_order
from .pair_locality import check_order
from .position_delivery import delivered_positions
from .progressive_attribute_channel import THREE_RATES
from .rendering import RenderReference
from .sibling_geometry import BLOCK
from .sibling_geometry_audit import cameras


@dataclass
class Source:
    name: str
    raw: torch.Tensor
    grid: np.ndarray
    geom: Geometry
    degree: int
    record: dict
    source: Path
    order: np.ndarray | None = None  # Morton index -> original PLY row, sender only

    @property
    def blocks(self):
        return (len(self.grid)+BLOCK-1)//BLOCK

    def views(self, *, selected=None):
        rec = self.record
        train, valid = rec['train_view_names'], rec['validation_view_names']
        ids = train+valid+rec['test_view_names']
        if len(set(ids)) != len(ids) or (selected is None and (not train or not valid)):
            raise ValueError('invalid camera partitions')
        names = train+valid if selected is None else list(selected)
        if not names or len(set(names)) != len(names) or not set(names).issubset(ids):
            raise ValueError('invalid requested cameras')
        views = cameras(self.source, dict(rec, test_view_names=names))
        reference = RenderReference(self.raw, self.degree, rec['white_background'])
        reference.max_cache_bytes = 512*1024**2
        return views, reference


def sources(manifest, root, records, *, evaluation=False):
    spec = read(manifest)
    if root is None:
        root = (manifest.parent/spec.get('root', '.')).resolve()
    selected = {v['name']: v for v in spec['scenes'] if v['name'] in records}
    for name, record in records.items():
        entry = selected[name]
        role = entry.get('role', 'train')
        if role != 'train' and not (evaluation and role == 'heldout'):
            raise ValueError(f'{name} is not a training scene')
        path = root/entry['ply']
        if record['ply_sha256'] != digest(path):
            raise ValueError(f'{name} PLY differs from the online training bundle')
        raw, degree = read_ply(path)
        if role == 'heldout':
            from .allocation import scene_fingerprint
            if scene_fingerprint(raw) != record['fingerprint']:
                raise ValueError(f'{name} held-out PLY differs from the attribute checkpoint')
        geom = Geometry.fit(raw[:, :3], 16)
        grid = geom.quantize(raw[:, :3]).numpy()
        order = morton_order(grid)
        yield Source(name, raw[order], grid[order], geom, degree, record, root/entry['source'], order)


@dataclass
class Packet:
    points: np.ndarray
    counts: np.ndarray
    gains: torch.Tensor
    tiers: torch.Tensor
    received: torch.Tensor | None
    attribute_uses: int
    # 仅标记本地仿真路径。双方预装同一保护模型，包中没有方向参数。
    protected: bool = False

    def gain_counts(self):
        """The public positive tier sequence determines which increments have donors."""
        return np.maximum.reduceat(self.tiers.cpu().numpy(), np.r_[0, self.counts.cumsum()[:-1]])


def layout(scene, start, blocks, seed, *, highest=3):
    if highest not in (2, 3):
        raise ValueError('混档交付仅支持 q2 或 q3 为最高档')
    if start < 0 or blocks < 1 or start+blocks > scene.blocks:
        raise ValueError('window is outside this scene')
    sl = slice(start*BLOCK, (start+blocks)*BLOCK)
    grid = scene.grid[sl]
    positions = F.pad(torch.tensor(grid/65535., dtype=torch.float32), (0, 0, 0, -len(grid) % BLOCK))
    active = torch.arange(len(positions)).reshape(-1, BLOCK) < len(grid)
    q = sample_layout(positions.reshape(-1, BLOCK, 3), active, highest, scene.geom.span,
                      torch.Generator().manual_seed(seed))
    return sl, q


def encode_block_batch(scene, attr, raw, plan, first_block):
    """Recompute the semantic support and the sender graph after any change to q0."""
    f, _ = to_features(raw.to(plan.device), scene.geom, attr)
    f = F.pad(f, (0, 0, 0, -len(f) % BLOCK)).reshape(-1, BLOCK, f.shape[-1])
    y = attr.semantic.encode(f, plan > 0)
    exact = delivered_positions(f[..., :3], plan, attr.cfg)
    options = dict(source_attributes=f[..., 3:]) if getattr(attr, 'direction_sender', None) is not None else {}
    code, scale = attr.encode(y, plan, 10., first_block=first_block, xyz=exact, **options)
    return code, scale, y, exact


@torch.no_grad()
def packet(scene, attr, start, blocks, layout_seed, db, draw, batch, *, attributes, sender_order=None,
           highest=3):
    """Only the sender reads source attributes and source XYZ. Keep q0 out of the wire."""
    sl, q = layout(scene, start, blocks, layout_seed, highest=highest)
    labels = q.flatten()[:len(scene.grid[sl])].numpy()
    ids, active, counts = source_order(labels)
    if len(active) != blocks or not (q.amax(1) == highest).all():
        raise ValueError('每个非空计算块都需要包含当前最高档')
    if sender_order is not None:
        check_order(sender_order, counts, labels[ids])
        ids = ids[sender_order]
    device = attr.attr_mean.device
    attr.set_scene_geometry(scene.geom)
    waves, gains = [], []
    raw = scene.raw[sl]
    for i in range(0, blocks, batch):
        plan = q[i:i+batch].to(device)
        code, scale, _, _ = encode_block_batch(scene, attr, raw[i*BLOCK:(i+batch)*BLOCK], plan, start+i)
        gains.append(scale)
        if attributes:
            waves.append(code.flatten(0, 1))
    tiers = torch.as_tensor(labels[ids], device=device, dtype=torch.long)
    received, uses = None, 0
    if attributes:
        z = torch.cat(waves)[torch.as_tensor(ids, device=device)]
        mask = attr.symbol_mask(tiers, z.shape[1])
        wire = z[mask].reshape(-1, 2)
        uses = len(wire)
        # The geometry streams occupy offsets 0..55 and separate high seed bands.
        received = torch.zeros_like(z)
        eps = noise(wire, draw+56, db)
        if sender_order is not None:
            # 配对评估时让同一个高斯经历同一份属性噪声。接收端只看到重排后上链的行。
            original = torch.zeros_like(z)
            original[mask] = eps.flatten()
            eps = original[torch.as_tensor(sender_order, device=device)][mask].reshape(-1, 2)
        received[mask] = (wire+eps).flatten()
    return Packet(scene.grid[sl][ids]/65535., counts, torch.cat(gains), tiers, received, uses)


def receiver_batches(packet, rx, batch, unit):
    """按接收块恢复补齐后的符号、档位和坐标，保留实际收包行号。"""
    if packet.received is None:
        raise ValueError('attribute signal required for rendering')
    offsets = np.r_[0, packet.counts.cumsum()]
    slots = torch.arange(BLOCK, device=unit.device)
    for i in range(0, len(packet.counts), batch):
        n = min(batch, len(packet.counts)-i)
        start, stop = offsets[i], offsets[i+n]
        live = slots[None] < torch.as_tensor(packet.counts[i:i+n, None], device=unit.device)
        rows = slice(start, stop)
        q = packet.tiers.new_zeros((n, BLOCK))
        q[live] = packet.tiers[rows]
        z = packet.received.new_zeros(n, BLOCK, packet.received.shape[-1])
        z[live] = packet.received[rows]
        xyz = unit.new_zeros(n, BLOCK, 3)
        part = unit[rows]
        xyz[live] = part
        highest = int(q.max())
        width = 2*THREE_RATES[highest]
        yield rows, part, live, z[..., :width], rx.gains[i:i+n, :highest], q, xyz


def _decode_batches(attr, packet, rx, batch, unit):
    protection = getattr(attr, 'allocation_protection', None)
    if bool(protection) != getattr(packet, 'protected', False):
        raise ValueError('分配器的发包和解码保护模式不一致')
    if protection:
        z = protection(packet.received, packet.tiers, packet.counts, float(rx.power)*.5)
        packet = replace(packet, received=z, protected=False)
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    for rows, part, live, z, scales, q, xyz in receiver_batches(packet, rx, batch, unit):
        y, _ = attr.receive(z, scales, q, xyz, 10., noise_variance=rx.power*.5)
        if getattr(attr, 'delivery_decoder', None) is None:
            f = attr.semantic.decode(y, live, xyz)
        else:
            f = attr.decode_received(y, q, xyz, rx.power*.5)
        yield rows, part, to_raw(f[live], geom, attr)


@torch.no_grad()
def decoded_scene(attr, packet, rx, batch):
    return torch.cat([raw for _, _, raw in _decode_batches(attr, packet, rx, batch, rx.unit)])


def render_gradient(attr, packet, rx, batch, task):
    """One camera at a time. Replay the same received symbols to propagate RGB gradients."""
    scene = decoded_scene(attr, packet, rx, batch).requires_grad_(True)
    loss = task.backward_scene(scene)
    unit = rx.unit.detach().requires_grad_(True)
    grad = torch.empty_like(unit)
    for rows, part, raw in _decode_batches(attr, packet, rx, batch, unit):
        grad[rows] = torch.autograd.grad(raw, part, scene.grad[rows])[0]
    if not torch.isfinite(grad).all():
        raise FloatingPointError('nonfinite XYZ gradient through attribute receiver')
    return loss, grad
