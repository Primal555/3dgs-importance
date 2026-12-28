"""每段使用同一份组均值、倍率和块预算。只有组内差异的正交方向参与比较。"""
import torch

from .block_direction import RATIO
from .coordinated_direction import FIXED
from .independent_direction import LOCAL
from .mean_direction_model import grouped
from .mean_power import gain_map
from .progressive_power import section


def net_choice(model, x, live, prefix):
    """固定原发送网络的选择。增强层的共同观测来自原保护组的已发前缀。"""
    if prefix is None:
        wire, frame, ratio, _ = model.transfer(x, live)
    else:
        _, mu, n = grouped(x, live)
        valid = live.unflatten(1, (-1, LOCAL))
        cue = prefix.unflatten(1, (-1, LOCAL)).masked_fill(~valid[..., None], 0.).sum(2)/n.clamp_min(1)
        wire, coefs = model.transfer(x, live, cue)
        frame = model.axes(model.shared(), coefs)
        ratio = torch.full_like(n, FIXED)
    return wire, frame, ratio


def known_map(code, live, common, axes, ratio, variance=None):
    """双端已知选向及相对倍率，接收端仍从观测估计物理块缩放。"""
    x, mu, n = grouped(code, live)
    return gain_map(x, mu, n, live, common, axes, ratio, variance)


def energy_parts(code, live, common):
    x, mu, n = grouped(code, live)
    d = (x-mu.unsqueeze(2)).masked_fill(~live.unflatten(1, (-1, LOCAL))[..., None], 0.)
    total = x.square().sum((1, 2, 3))
    dc = ((mu @ common).square()*n).sum((1, 2))
    if (total <= 0).any():
        raise ValueError('存在总能量为零的交付块')
    return total, dc, d.mT @ d


def trace(m):
    return m.diagonal(dim1=-2, dim2=-1).sum(-1)


def capture(m, u):
    return ((m @ u)*u).sum((-2, -1))


def leading(m, fallback, active=None):
    """无观测或无差异的组保留原网络轴。"""
    if active is None:
        active = trace(m) > 0
    out = fallback.clone()
    if active.any():
        w = m[active]
        scale = w.abs().amax((-2, -1), keepdim=True).clamp_min(1e-100)
        out[active] = torch.linalg.eigh(w/scale).eigenvectors[..., -out.size(-1):]
    return out


def cost_terms(response, m, energy, ratio):
    """块内先放大，再恢复原功率。第一项为缩放平方，第二项为逆放大后的响应。"""
    total, dc, c = energy
    a = 1+(RATIO**2-1)*dc/total
    b = trace(response).sum(1)+(m[..., 0]-(1-RATIO**-2)*m[..., 1]).sum(1)
    g = ratio.squeeze(-1).square()
    return a, b, (g-1)[..., None, None]*c/total[:, None, None, None], (1-g.reciprocal())[..., None, None]*response


def evaluate_terms(terms, axes):
    a, b, inc, relief = terms
    return a+capture(inc, axes).sum(1), b-capture(relief, axes).sum(1)


def local_energy_axes(response, mean, energy, ratio, initial, iterations=4):
    """交替最小化每块 log(缩放平方)+log(逆变换后响应) 的切线上界。

    在当前 (A, B) 处，下一步每组取 relief-(B/A)*inc 最大的 r 个特征方向。
    用实际乘积复核，低响应块或数值误差导致代价上升时保留上一步。
    """
    terms = cost_terms(response, mean, energy, ratio)
    _, _, inc, relief = terms
    axes = initial
    a, b = evaluate_terms(terms, axes)
    history = [(a*b).sum()]
    active = trace(response) > 0
    for _ in range(iterations):
        score = relief-(b/a)[:, None, None, None]*inc
        candidate = leading(score, axes, active)
        x, y = evaluate_terms(terms, candidate)
        use = (x*y < a*b) & (y >= 0)
        axes = torch.where(use[:, None, None, None], candidate, axes)
        a, b = torch.where(use, x, a), torch.where(use, y, b)
        history.append((a*b).sum())
    return axes, torch.stack(history)


def normalize_endpoints(grams, means, normalizers):
    """每个目标的本段响应先按全场景归一，保留组间强弱，随后各终点等权。"""
    if not len(grams) == len(means) == len(normalizers) or not normalizers or min(normalizers) <= 0:
        raise ValueError('终点个数或归一化基准错误')
    def avg(items):
        return sum(x/z for x, z in zip(items, normalizers, strict=True))/len(items)
    return avg(grams), avg(means)


def spectrum_pair(fit, test):
    """每 16 个点按相同的 24 维预算比较三种选择。所有方向只从校准集求得。"""
    if fit.shape != test.shape or fit.shape[-2:] != (96, 96):
        raise ValueError('需要对齐的 96 维整段响应')
    fit = fit.reshape(-1, 96, 96)
    test = test.reshape(-1, 96, 96)
    live = trace(fit) > 0
    out = {'fit_total': trace(fit).sum(), 'test_total': trace(test).sum(),
           'test_visible': trace(test)[live].sum()}
    # 未被校准视角观察到的组没有可拟合方向，只在共同可见的组上比较三者。
    fit, test = fit[live], test[live]
    scale = trace(fit).clamp_min(1e-100)[:, None, None]
    normed = fit/scale
    eigs, projections, joint = [], [], []
    for i, rank in enumerate((4, 8, 12), 1):
        sl = section(i)
        e, u = torch.linalg.eigh(normed[:, sl, sl])
        val = ((test[:, sl, sl] @ u)*u).sum(1)
        eigs.append(e)
        projections.append(val)
        out[f'fixed_fit_{i}'] = (e[:, -rank:].sum(-1)*scale[:, 0, 0]).sum()
        out[f'fixed_test_{i}'] = val[:, -rank:].sum()
    e = torch.cat(eigs, -1)
    ids = e.topk(24, dim=-1).indices
    out['flex_fit'] = (e.gather(1, ids).sum(-1)*scale[:, 0, 0]).sum()
    out['flex_test'] = torch.cat(projections, -1).gather(1, ids).sum()
    out['fixed_fit'] = sum(out[f'fixed_fit_{i}'] for i in (1, 2, 3))
    out['fixed_test'] = sum(out[f'fixed_test_{i}'] for i in (1, 2, 3))
    ej, u = torch.linalg.eigh(normed)
    axes = u[:, :, -24:]
    out['joint_fit'] = (ej[:, -24:].sum(-1)*scale[:, 0, 0]).sum()
    out['joint_test'] = capture(test, axes).sum()
    for i in range(1, 4):
        sl = section(i)
        count = ((ids >= sl.start) & (ids < sl.stop)).sum(-1)
        out[f'flex_rank_{i}'] = (count*trace(fit)).sum()
        joint.append(axes[:, sl].square().sum(1))
    # 方向在多个段上的投影比例仅用于描述跨段参与程度。
    out['mix_fit'] = ((1-torch.stack(joint).amax(0))*ej[:, -24:]*scale[:, 0]).sum()
    return out
