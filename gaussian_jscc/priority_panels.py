"""固定 B80 布局，多组相机下用两批独立 AWGN 评估升档排序的重复性。"""
import random

import torch

from .context_exchange import verify
from .priority_residual import candidates


PANELS = 3
DRAWS = 4
VIEWS = 32


def camera_panels(scene, seed, original_names):
    names = scene.record['train_view_names']
    held = set(scene.record['validation_view_names']+scene.record['test_view_names'])
    first = set(original_names)
    if (len(first) != VIEWS or len(original_names) != VIEWS or not first.issubset(names)
            or held.intersection(names) or len(names) != len(set(names))):
        raise ValueError('需要互不重叠的训练、验证与测试视角')
    extra = random.Random(seed+311).sample([k for k in names if k not in first], (PANELS-1)*VIEWS)
    return [original_names]+[extra[i:i+VIEWS] for i in range(0, len(extra), VIEWS)]


def expanded_candidates(base, score, seed, radius):
    """复用首轮四个方案。每道边界再采四组可翻转的点对，优先覆盖新点。"""
    existing = list(candidates(base, score, seed))
    yield from existing
    rng = torch.Generator().manual_seed(seed+503)
    width = 32
    for low in (1, 2):
        lo = score.masked_fill(base != low, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :width]
        hi = score.masked_fill(base != low+1, torch.inf).argsort(dim=1, stable=True)[:, :width]
        gap = score.gather(1, hi)[:, None, :]-score.gather(1, lo)[:, :, None]
        valid = ((base.gather(1, lo) == low)[:, :, None] & (base.gather(1, hi) == low+1)[:, None, :]
                 & (gap < 2*radius))
        del gap
        seen = torch.zeros_like(base)
        for _, pair in existing:
            rows, a, b, _ = pair[pair[:, 3] == low-1].T
            if len(rows):
                seen[rows, a] += 1
                seen[rows, b] += 1
                valid[rows] &= ~((lo[rows] == a[:, None])[:, :, None] & (hi[rows] == b[:, None])[:, None, :])
        for _ in range(4):
            usage = seen.gather(1, lo)[:, :, None]+seen.gather(1, hi)[:, None, :]
            draw = torch.rand(valid.shape, generator=rng) - usage
            rows = torch.where(valid.flatten(1).any(1))[0]
            if not len(rows):
                break
            chosen = draw.masked_fill_(~valid, -torch.inf).flatten(1).argmax(1)[rows]
            left, right = chosen//width, chosen % width
            valid[rows, left, right] = False
            a, b = lo[rows, left], hi[rows, right]
            seen[rows, a] += 1
            seen[rows, b] += 1
            plan = base.clone()
            plan[rows, a], plan[rows, b] = low+1, low
            verify(base, plan)
            yield plan, torch.stack((rows, a, b, torch.full_like(rows, low-1)), 1)


def halves(gain):
    """相同的相机构成，每个半组从每组视角取两次独立噪声。"""
    if gain.ndim != 2 or gain.size(1) != PANELS*DRAWS or not gain.isfinite().all():
        raise ValueError('需要三个相机组各四次独立观测')
    return gain.reshape(len(gain), PANELS, 2, DRAWS//2).mean((1, 3)).unbind(1)


def panel_targets(gap, head, gain, radius):
    """两半均值方向相反时，目标退回共享排序的概率。按跨半组一致性与估计精度软化标签。"""
    a, b = halves(gain)
    if (len(a) != len(gap) or head.shape != gap.shape or radius <= 0 or (gap > 0).any()
            or not gap.isfinite().all() or not ((head == 0) | (head == 1)).all()):
        raise ValueError('交换标签与排序不一致')
    avg = (a+b)*.5
    agree = (2*a*b).clamp_min(0)/(a.square()+b.square()).clamp_min(1.e-40)
    # 每个相机组分别估计噪声方差，随后合成等权均值的标准误。
    var = gain.view(len(a), PANELS, DRAWS).var(2).mean(1)/(PANELS*DRAWS)
    confidence = agree * avg.abs()/(avg.abs()+var.sqrt()).clamp_min(1.e-20)
    prior = (gap/radius).sigmoid()
    target = prior + confidence*((avg > 0).double()-prior)
    weight = torch.zeros_like(avg)
    for k in (0, 1):
        valid = (head == k) & (avg != 0) & (gap > -2*radius)
        if not valid.any():
            raise ValueError('该升档方向缺少可翻转的有效样本')
        size = avg[valid].abs()
        w = (size/size.mean()).clamp_max(4.).sqrt()
        weight[valid] = w/w.sum()
    return target.float(), (weight*(len(weight)/2)).float()


def consistency(gain, head, gap, radius):
    a, b = halves(gain)
    result = {}
    for k, name in enumerate(('q12', 'q23')):
        mask = (head == k) & (gap > -2*radius)
        x = gain[mask].reshape(-1, PANELS, DRAWS)
        i, j = torch.triu_indices(DRAWS, DRAWS, 1)
        result[name] = dict(reachable=int(mask.sum()),
                            single_flip=float((x[:, :, i]*x[:, :, j] < 0).double().mean()),
                            half_flip=float((a[mask]*b[mask] < 0).double().mean()),
                            two_positive=int(((a[mask] > 0) & (b[mask] > 0)).sum()),
                            two_negative=int(((a[mask] < 0) & (b[mask] < 0)).sum()))
    return result
