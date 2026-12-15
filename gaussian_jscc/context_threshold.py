"""由预算和发送端场景统计预测可选升级门槛的相对失真。"""
import torch

from .pointnet_context import gather

MODES = ('shared', 'budget', 'scene')


@torch.no_grad()
def describe(scene, data):
    """每个高斯各计一次。最近邻来自发送端真实图，剔除自身和填充。"""
    values = torch.zeros(4, dtype=torch.float64)
    raw = scene.raw.cpu()
    for i in range(0, len(data.valid), 128):
        sl = slice(i, i+128)
        valid = data.valid[sl]
        edges = data.edges[sl]
        w, k = edges.max(2)
        near = (w > 0) & valid
        ids = data.ids[sl].long().gather(2, k[..., None])
        latent = data.points[sl, :, 59:].float()
        peer = gather(latent, ids).squeeze(2)
        cos = torch.nn.functional.cosine_similarity(latent, peer, dim=2)
        block = raw[i*valid.shape[1]:(i+len(valid))*valid.shape[1], :7]
        temp = torch.zeros(*valid.shape, 7)
        temp[valid] = block
        radius = temp[..., 4:7].mean(2).clamp(-20, 10).exp()
        xyz = temp[..., :3]
        dist = (xyz-gather(xyz, ids).squeeze(2)).norm(dim=2)
        values[0] += block[:, 3].sigmoid().double().sum()
        values[1] += (radius/(radius+dist))[near].double().sum()
        values[2] += ((1+cos[near])*.5).double().sum()
        values[3] += near.sum()
    if not values.isfinite().all() or not values[3] or not len(raw):
        raise ValueError('场景需要真实近邻')
    return torch.cat((values[:1]/len(raw), values[1:3]/values[3]))


def fit(features, anchors, choices, distortion):
    """在每个预算锚点拟合带收缩的线性残差，目标为相对同批基线的对数损失。"""
    x, y = features.double(), distortion.double()
    knots = torch.as_tensor(anchors, dtype=torch.float64)
    gaps = torch.as_tensor(choices, dtype=torch.float64)
    if (x.ndim != 2 or len(x) < 2 or x.shape[1] == 0 or not x.isfinite().all() or knots.ndim != 1
            or len(knots) < 2 or not (knots.diff() > 0).all() or not (knots > 0).all()
            or gaps.ndim != 2 or len(gaps) < 2 or gaps.shape[1] != 2 or not (gaps >= 0).all()
            or not gaps.isfinite().all() or not knots.isfinite().all()
            or y.shape != (len(x), len(knots), len(gaps)) or not (y > 0).all() or not y.isfinite().all()):
        raise ValueError('训练场景、候选门槛或成组失真无效')
    relative = (y/y[:, :, :1]).log()
    shared = relative.mean(0)
    center = x.mean(0)
    # 只有两个训练场景。只沿观测到的场景变化方向做收缩估计，避免小方差特征被放大。
    radius = (x-center).norm(dim=1).max().clamp_min(1.e-6)
    u = (x-center)/radius
    residual = (relative-shared).flatten(1)
    weights = torch.linalg.solve(u.T@u + torch.eye(u.shape[1], dtype=u.dtype), u.T@residual)
    return dict(knots=knots, gaps=gaps, shared=shared, center=center,
                radius=radius, weights=weights.reshape(len(center), *shared.shape))


def predict(model, feature, percent, mode):
    """三组使用同一批训练结果和备选动作。预测时只需要源场景与允许的预算。"""
    x, knots = model['shared'], model['knots']
    if (mode not in MODES or not knots[0] <= percent <= knots[-1]
            or feature.shape != model['center'].shape or not feature.isfinite().all()):
        raise ValueError('未训练的预算范围、场景统计或控制方式')
    if mode == 'scene':
        value = (feature.double()-model['center'])/model['radius']
        value = value/value.norm().clamp_min(1.)
        x = x+torch.einsum('d,dbk->bk', value, model['weights'])
    if mode == 'shared':
        risk = x.mean(0)
    else:
        hi = int(torch.searchsorted(knots, float(percent)).clamp(1, len(knots)-1))
        t = (percent-knots[hi-1])/(knots[hi]-knots[hi-1])
        risk = torch.lerp(x[hi-1], x[hi], t)
    index = int(risk.argmin())
    return dict(index=index, gaps=model['gaps'][index].tolist(), log_relative_loss=risk.tolist())
