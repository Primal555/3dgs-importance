"""局部切平面。收发端各自从可见坐标拟合，源点云的形状仅用于训练和评估。"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .losses import rotation_matrix
from .pointnet_context import gather


@dataclass
class Planes:
    normal: torch.Tensor
    confidence: torch.Tensor
    radius: torch.Tensor


def _fit(offset, weight):
    # 查询点位于原点，权重为 1。协方差按迹归一化，避免小尺度下的数值退化。
    w = weight / (1 + weight.sum(-1, keepdim=True))
    mean = (offset*w[..., None]).sum(-2)
    cov = (offset*w[..., None]).transpose(-1, -2) @ offset - mean[..., :, None]*mean[..., None, :]
    trace = cov.diagonal(dim1=-2, dim2=-1).sum(-1)
    cov = cov / trace.clamp_min(1e-8)[..., None, None]
    # 批量对称 3×3 特征分解。只需求最小特征向量，避免逐批同步 CUDA。
    eye = torch.eye(3, device=cov.device, dtype=cov.dtype)
    centered = cov - eye/3
    scale = (centered.square().sum((-2, -1))/6).sqrt().clamp_min(1e-8)
    a, b, c = (centered/scale[..., None, None]).unbind(-2)
    theta = ((a * torch.linalg.cross(b, c)).sum(-1)*.5).clamp(-1., 1.).acos()/3
    hi = 1/3 + 2*scale*theta.cos()
    lo = 1/3 + 2*scale*(theta + 2*torch.pi/3).cos()
    mid = 1 - hi - lo
    rows = cov - eye*lo[..., None, None]
    vec = torch.linalg.cross(rows, rows.roll(1, -2))
    best = vec.square().sum(-1).argmax(-1)
    normal = vec.gather(-2, best[..., None, None].expand(*best.shape, 1, 3)).squeeze(-2)
    confidence = ((mid-lo)/hi.clamp_min(1e-6)).clamp(0, 1)
    valid = (trace > 1e-8) & (confidence > 1e-3) & (normal.norm(dim=-1) > 1e-7)
    return F.normalize(normal, dim=-1).masked_fill(~valid[..., None], 0.), confidence*valid


@torch.no_grad()
def fit_planes(graph):
    offset = graph.position[..., :3].float()
    distance = graph.position[..., 3].float()
    valid = graph.valid & (distance > 1e-6)
    weights = valid / (1 + 4*distance.square())
    normal, confidence = _fit(offset, weights)
    # 第二遍抑制偏离初始切平面的点。初次拟合不确定时降低重加权幅度。
    height = (offset*normal[..., None, :]).sum(-1)
    robust = 1 / (1 + confidence[..., None]*(height/.15).square())
    normal, confidence = _fit(offset, weights*robust)
    support = ((valid.sum(-1)-2)/4).clamp(0, 1)
    # 同一块内 spacing 相同，两个半径之比保留真实尺度之比。
    radius = graph.position[..., 4].float().masked_fill(~valid, 0).amax(-1).expm1()
    return Planes(normal, confidence*support, radius)


@torch.no_grad()
def surface_features(graph):
    """七项无方向歧义的边特征。缓存只在当前图内部复用。"""
    if graph.surface_edges is None:
        if graph.planes is None:
            graph.planes = fit_planes(graph)
        p = graph.planes
        n, m = p.normal[..., None, :], gather(p.normal, graph.ids)
        offset = graph.position[..., :3]
        h = (offset*n).sum(-1).abs()
        t = (offset.square().sum(-1)-h.square()).clamp_min(0).sqrt()
        other_h = (offset*m).sum(-1).abs()
        parallel = (n*m).sum(-1).abs().clamp_max(1.)
        own = p.confidence[..., None].expand_as(h)
        peer = gather(p.confidence, graph.ids)
        log_r = p.radius.clamp_min(1e-6).log()
        ratio = (gather(log_r, graph.ids)-log_r[..., None]).clamp(-4, 4)
        edges = torch.stack((h, t, other_h, parallel, own, peer, ratio), -1)
        graph.surface_edges = edges.masked_fill(~graph.valid[..., None], 0)
    return graph.surface_edges


def _shape(raw, center, donor, tangent, normal, distance, weight):
    # R diag(s) 的各列是高斯主轴，方向半径为 ||diag(s) R^T u||。
    axes = rotation_matrix(raw[:, 7:11])*raw[:, None, 4:7].exp()

    def radius(idx, direction):
        return (axes[idx]*direction[..., None]).sum(-2).norm(dim=-1).clamp_min(1e-9)

    extent = radius(center, tangent) + radius(donor, tangent)
    cover = extent / (distance + extent)
    thickness = radius(donor, normal).log()
    patch = (weight*thickness).sum(-1) / weight.sum(-1).clamp_min(1e-8)
    return cover, patch


def surface_errors(pred, target, graph, active, xyz, *, chunks=None):
    """仅比较同一批有效点上的形状。xyz 为收包位置，使用和高斯半径相同的世界单位。"""
    with torch.no_grad():
        h, t, other_h, alignment, own, peer, _ = surface_features(graph).unbind(-1)
        normal = graph.planes.normal[..., None, :]
        delta = gather(xyz, graph.ids) - xyz[:, :, None]
        tangent = delta - (delta*normal).sum(-1, keepdim=True)*normal
        distance = tangent.norm(dim=-1)
        tangent = F.normalize(tangent, dim=-1)
        weight = own*peer*alignment.square()/(1 + (h/.15).square() + (other_h/.15).square())
        weight = weight.masked_fill(~graph.valid | (t < 1e-4) | (distance < 1e-8), 0.)
        idx = (active.flatten().long().cumsum(0)-1).clamp_min(0).reshape_as(active)
        args = (idx[..., None], gather(idx, graph.ids), tangent, normal, distance, weight)
        ref_cover, ref_patch = _shape(target, *args)
    cover, patch = _shape(pred, *args)
    mass = weight.sum()
    if chunks:
        # 各原批的参考面置信度总和不同，先在批内归一化，再按保留点数汇总。
        stats = torch.stack((((cover-ref_cover).abs()*weight).sum((1, 2)),
                             ((patch-ref_patch).abs()*weight.sum(-1)).sum(1),
                             weight.sum((1, 2)), active.sum(1)), -1)
        coverage, thickness, norm, kept = torch.stack([b.sum(0) for b in stats.split(chunks)]).unbind(1)
        coeff = kept / kept.sum() / norm.clamp_min(1e-8)
        return (coverage*coeff).sum(), (thickness*coeff).sum(), mass
    coverage = ((cover-ref_cover).abs()*weight).sum() / mass.clamp_min(1e-8)
    thickness = ((patch-ref_patch).abs()*weight.sum(-1)).sum() / mass.clamp_min(1e-8)
    return coverage, thickness, mass
