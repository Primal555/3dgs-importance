"""从发送端内容和邻域学习四维保护子空间，支持离线蒸馏和信道端到端训练。"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .attribute_neighborhood import neighborhood
from .data import to_features
from .directional_power import DONOR_FLOOR, MAX_RATIO, RANK, energy, project, recover, transfer
from .online_geometry_scene import BLOCK
from .pointnet_context import gather
from .position_delivery import delivered_positions
from .sensitive_subspace import WIDTH


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.LayerNorm(outputs), nn.SiLU())


def orthogonal_frame(normals, axes):
    # 反射只选定子空间。基向量换序或翻转不影响功率分配。
    basis = axes
    for normal in F.normalize(axes + .8*normals.tanh(), dim=-1).unbind(-2):
        v = normal.unsqueeze(-2)
        basis = basis - 2*(basis*v).sum(-1, keepdim=True)*v
    return basis.transpose(-1, -2)


class DirectionSender(nn.Module):
    """输入仅来自发送端。所有场景、所有点共享参数。"""
    def __init__(self):
        super().__init__()
        self.latent = mlp(128, 96)
        self.attributes = mlp(56, 48)
        self.symbols = mlp(WIDTH, 64)
        self.condition = mlp(2, 16)
        self.edges = nn.Sequential(nn.Linear(2*WIDTH+5, 32), nn.SiLU(), nn.Linear(32, 49))
        self.self_path = mlp(224, 192)
        self.peer_path = mlp(48, 64)
        self.fusion = mlp(272, 256)
        self.blocks = nn.ModuleList(nn.Sequential(mlp(256, 256), nn.Linear(256, 256)) for _ in range(2))
        self.output = nn.Linear(256, RANK*WIDTH)
        self.register_buffer('axes', torch.eye(WIDTH)[:RANK].contiguous(), persistent=False)

    def representation(self, features, ids, valid, position, snr, *, hidden=None):
        attrs, y, z = features.split([56, 128, WIDTH], -1)
        level = energy(z).log1p()
        cond = torch.cat((level, torch.full_like(level, snr/20.)), -1)
        own = torch.cat((self.latent(y), self.attributes(attrs), self.symbols(z), self.condition(cond)), -1)
        neighbors = gather(z, ids)
        edge = self.edges(torch.cat((neighbors, neighbors-z.unsqueeze(-2), position), -1))
        logits = edge[..., 0].masked_fill(~valid, torch.finfo(edge.dtype).min)
        weights = logits.softmax(-1)*valid
        peers = (edge[..., 1:]*weights.unsqueeze(-1)).sum(-2)
        x = self.fusion(torch.cat((own, peers), -1))
        x = x + torch.cat((self.self_path(own), self.peer_path(peers)), -1)
        if hidden is not None:
            x = x + hidden
        for layer in self.blocks:
            x = x + layer(x)
        return x

    def forward(self, features, ids, valid, position, snr=10.):
        x = self.representation(features, ids, valid, position, snr)
        return orthogonal_frame(self.output(x).unflatten(-1, (RANK, WIDTH)), self.axes)


class ChannelDirectionSender(DirectionSender):
    """发送端独有的四方向功率调配。方向和增益均只通过信道重建目标学习。"""
    def __init__(self, hidden):
        super().__init__()
        self.channel_hidden = mlp(hidden, 256)
        self.strength = nn.Linear(256, RANK)
        # 初始轻度放大，保证第一步方向和增益都有梯度。幅度上限沿用原实验的两倍。
        nn.init.normal_(self.strength.weight, std=.005)
        nn.init.constant_(self.strength.bias, -2.)

    def forward(self, attributes, latent, hidden, z, graph, active, snr, details=None):
        if attributes is None or attributes.shape != (*active.shape, 56):
            raise ValueError('q1 方向发送端需要每个高斯的 56 维源属性')
        valid = graph.valid & active.unsqueeze(-1) & gather(active, graph.ids)
        features = torch.cat((attributes, latent, z), -1).masked_fill(~active[..., None], 0.)
        x = self.representation(features, graph.ids, valid, graph.position, snr, hidden=self.channel_hidden(hidden))
        u = orthogonal_frame(self.output(x).unflatten(-1, (RANK, WIDTH)), self.axes)
        gain = self.strength(x).sigmoid()
        projected = (u * z.unsqueeze(-1)).sum(-2)
        scaled = z + (u * (gain * projected).unsqueeze(-2)).sum(-1)
        norm = torch.linalg.vector_norm
        scale = norm(z, dim=-1, keepdim=True).clamp_min(1.e-20) / norm(
            scaled, dim=-1, keepdim=True).clamp_min(1.e-20)
        sent = (scaled * scale).masked_fill(~active[..., None], 0.)
        if details is not None:
            # 只供发送端统计。码字修复的目标为实际发射波形。
            details.update(direction_basis=u.detach(), direction_gain=gain.detach(),
                           unprotected=z.detach())
        return sent


def overlap(a, b):
    return (a.transpose(-1, -2) @ b).square().sum((-1, -2))/RANK


def direction_loss(pred, target, visible):
    score = overlap(pred, target)
    return ((1.-score)*visible).sum()/visible.sum().clamp_min(1)


def teacher_labels(frames, responsive):
    # codeword_sensitivity.fit_directions 对零渲染响应的行精确复制了随机对照。
    # 只取前四个特征向量，按八列原始存档识别这些占位行。
    local, random = frames['local'], frames['random']
    if local.ndim != 3 or local.shape[1:] != (WIDTH, 8) or random.shape != local.shape:
        raise ValueError('方向教师维度错误')
    valid = (local != random).any(dim=(-1, -2))
    if int(valid.sum()) != responsive or not responsive:
        raise ValueError('教师有效响应点与历史记录不符')
    u = local[..., :RANK].contiguous()
    if not torch.isfinite(u).all() or (u.transpose(-2, -1) @ u - torch.eye(RANK, device=u.device)).abs().max() > 2.e-6:
        raise ValueError('方向教师包含非正交或非有限值')
    return u, valid


@dataclass
class SenderCache:
    features: torch.Tensor
    ids: torch.Tensor
    valid: torch.Tensor
    position: torch.Tensor
    target: torch.Tensor
    visible: torch.Tensor
    points: int

    def inputs(self, indices):
        return tuple(v[indices] for v in (self.features, self.ids, self.valid, self.position))

    @torch.no_grad()
    def predict(self, sender, blocks):
        parts = [sender(*self.inputs(slice(i, i+blocks))) for i in range(0, len(self.features), blocks)]
        return torch.cat(parts).flatten(0, 1)[:self.points].contiguous()


@torch.no_grad()
def sender_cache(attr, scene, tx, teacher, visible, batch):
    device = tx.clean.received.device
    n = len(scene.raw)
    if (teacher.shape != (n, WIDTH, RANK) or visible.shape != (n,) or not tx.clean.tiers.eq(1).all()
            or not torch.equal(tx.ids, torch.arange(n, device=device))):
        raise ValueError('全 q1 的教师、Morton 块与实际发送行序不一致')
    attr.set_scene_geometry(scene.geom)
    slots = torch.arange(scene.blocks*BLOCK, device=device).view(-1, BLOCK)
    padding = slots.numel()-n
    z = F.pad(tx.clean.received, (0, 0, 0, padding)).view(*slots.shape, WIDTH)
    features, ids, valid, positions = [], [], [], []
    for i in range(0, scene.blocks, batch):
        raw = scene.raw[i*BLOCK:(i+batch)*BLOCK].to(device)
        f, _ = to_features(raw, scene.geom, attr)
        f = F.pad(f, (0, 0, 0, -len(raw) % BLOCK)).view(-1, BLOCK, 59)
        active = slots[i:i+batch] < n
        y = attr.semantic.encode(f, active)
        xyz = delivered_positions(f[..., :3], active.long(), attr.cfg)
        graph = neighborhood(attr.neighbor, xyz, active)
        features.append(torch.cat((f[..., 3:], y, z[i:i+batch]), -1))
        ids.append(graph.ids)
        valid.append(graph.valid & active.unsqueeze(-1) & gather(active, graph.ids))
        positions.append(graph.position)
    return SenderCache(torch.cat(features), torch.cat(ids), torch.cat(valid), torch.cat(positions),
                       F.pad(teacher.to(device), (0, 0, 0, 0, 0, padding)).view(*slots.shape, WIDTH, RANK),
                       F.pad(visible.to(device), (0, padding)).view_as(slots), n)


def transfer_amount(clean, u, percent):
    """每个方案独立应用相同的功率上下限。预测方案无需知道教师方向。"""
    if not 0 <= percent <= 100:
        raise ValueError('无效的能量转移比例')
    part = project(clean, u)
    limit = torch.minimum((MAX_RATIO-1)*energy(part), (1-DONOR_FLOOR)*energy(clean-part))
    total = energy(clean)
    return torch.minimum(total*(percent/100), limit).masked_fill(limit < 1.e-12*total, 0.)


@torch.no_grad()
def exact_replay(clean, noise, frame, reference, percent):
    """同噪声诊断。接收端免费知道发送端选用的基和两个实际增益。"""
    u, ref, z = frame.double(), reference.double(), clean.double()
    amount = transfer_amount(z, u, percent)
    sent, hi, lo, audit = transfer(clean, u, amount)
    zero = recover(sent, u, hi, lo)
    torch.testing.assert_close(zero, clean, atol=2.e-6, rtol=2.e-6)
    received = torch.stack([recover(sent+eps, u, hi, lo) for eps in noise])
    total = energy(z).sum()
    change = energy(project(sent.double(), ref))-energy(project(z, ref))
    def power(t):
        return sum(project(row.double(), ref).square().sum() for row in t)
    original = power(noise)
    projected = power(received-clean)
    other = noise.double().square().sum()-original
    audit.update(target_percent=percent, limited_points=int((amount < total.new_tensor(percent/100)*energy(z)).sum()),
                 clean_max_error=float((zero-clean).abs().max()), reference_percent=float(100*change.sum()/total),
                 reference_noise_ratio=float(projected/original.clamp_min(1.e-30)),
                 remaining_noise_ratio=float(((received-clean).double().square().sum()-projected)/other.clamp_min(1.e-30)))
    return received, audit


@torch.no_grad()
def frame_statistics(frame, reference, visible, gram, chunk=32768):
    """在独立相机和噪声上算渲染覆盖率。用投影矩阵之和计算不同高斯间的平均重叠。"""
    count = int(visible.sum())
    if count < 2 or gram.shape != (len(frame), WIDTH, WIDTH):
        raise ValueError('验证矩阵或有效点数错误')
    summary = torch.zeros(WIDTH, WIDTH, device=frame.device, dtype=torch.float64)
    hits = total = captured = 0.
    for i in range(0, len(frame), chunk):
        sl = slice(i, i+chunk)
        mask, a = visible[sl], frame[sl]
        g = gram[sl].to(a)
        total = total + g.diagonal(dim1=-2, dim2=-1).sum(dtype=torch.float64)
        captured = captured + ((g @ a)*a).sum(dtype=torch.float64)
        hits = hits + (overlap(a, reference[sl])*mask).sum(dtype=torch.float64)
        summary.add_(((a @ a.transpose(-1, -2))*mask[:, None, None]).sum(0, dtype=torch.float64))
    if not math.isfinite(float(total)) or total <= 0:
        raise ValueError('独立验证没有有效渲染响应')
    pair = (summary.square().sum()/RANK-count)/(count*(count-1))
    return dict(teacher_overlap=float(hits/count), pair_overlap=float(pair),
                validation_coverage=float(captured/total), supervised=count)
