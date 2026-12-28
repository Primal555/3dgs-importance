"""联合训练实际带噪恢复、匹配收发时的能量效率，以及错误逆变换对信号的损伤。"""
import torch

from .block_direction import RATIO
from .coordinated_direction import FIXED
from .coordinated_objective import PackedSamples, calibrated_gradients, norm
from .efficient_direction import EfficientDirection, mismatch
from .enhancement_direction_audit import gram_parts
from .independent_direction import LOCAL
from .jacobian_axis import capture, trace
from .mean_direction_model import grouped
from .mean_power import gain_map
from .paired_receiver import SIGMA
from .execution_chunks import profile_chunks


METRICS = ('objective', 'awgn', 'ideal', 'clean_damage', 'awgn_minus_ideal', 'gain_benefit',
           'normalization_cost', 'tx_ratio', 'ratio_mae', 'scale_relative_rmse', 'direction_overlap',
           'consistency_loss', 'weight', 'local_main_grad', 'consistency_grad', 'relative_grad',
           'cosine', 'shared_grad', 'grad_norm')


def summary_grams(factors, live, common):
    """预先计算组内差异的 Gram 矩阵、均值逆变换后的敏感度与原始总敏感度。"""
    mean, centered = gram_parts(factors, live)
    total = (trace(mean)+trace(centered)).sum(1)
    fixed = (1-RATIO**-2)*capture(mean, common).sum(1)
    return centered, torch.stack((total, fixed), -1)


def expected_loss(grams, frame, ratio, scale):
    """按物理块先扣除方向带来的方差收益，再计入恢复原总能量所需的噪声放大。"""
    centered, terms = grams
    total, fixed = terms.unbind(-1)
    gain = (1-ratio.squeeze(-1).square().reciprocal())*capture(centered, frame)
    benefit = fixed+gain.sum(1)
    effective = total-benefit
    cost = (scale.square()-1)*effective
    return (effective+cost).mean(), benefit.detach().mean(), cost.detach().mean()


def apply_decision(clean_wire, live, common, axes, ratio, scale):
    """锁定带噪观测给出的全部接收参数，包括整块尺度。干净波形只用于训练算损失。"""
    x, mu, _ = grouped(clean_wire, live)
    high_mean = (mu @ common) @ common.T
    diff = x-mu.unsqueeze(2)
    high = (diff @ axes) @ axes.mT
    wave = x+(1/RATIO-1)*high_mean.unsqueeze(2)+(ratio.reciprocal()-1).unsqueeze(2)*high
    return (wave.flatten(1, 2)*scale[:, None, None]).masked_fill(~live[..., None], 0.)


def paired_errors(model, code, live, prefix, eps, variance, generator):
    """始终用本端观测选向。辅助损失复用真实噪声下的接收决定，禁止重估干净尺度。"""
    common = model.basis[:, :model.rank]
    penalty = None
    if isinstance(model, EfficientDirection):
        x, mean, count = grouped(code, live)
        ratio = inferred = torch.full_like(count, FIXED)
        base = model.shared()
        u = model.choose(prefix, mean, count, None)
        tx = model.axes(base, u)
        sent, scale = gain_map(x, mean, count, live, common, tx, ratio, None)
        std = (variance/count.clamp_min(1)).sqrt()

        def noisy_mean(signal):
            e = torch.randn(signal.shape, dtype=signal.dtype, device=signal.device, generator=generator)
            return (signal+e*std).masked_fill(count == 0, 0.)

        obs, mu, _ = grouped(sent+eps, live)
        v = model.choose(noisy_mean(prefix), mu, count, variance)
        rx = model.axes(base, v)
        restored, estimate = gain_map(obs, mu, count, live, common, rx, inferred, variance)
        v2 = model.choose(noisy_mean(prefix), noisy_mean(grouped(sent, live)[1]), count, variance)
        valid = (count.squeeze(-1) > 1).to(code.dtype)
        weight = valid/valid.sum().clamp_min(1)
        error = mismatch(u, v)
        penalty = .5*((error+mismatch(u, v2))*weight).sum()
    else:
        sent, tx, ratio, scale = model.transfer(code, live)
        restored, rx, inferred, estimate = model.transfer(sent+eps, live, variance)
        valid = (live.unflatten(1, (-1, LOCAL)).sum(2) > 1).to(code.dtype)
        weight = valid/valid.sum().clamp_min(1)
        error = mismatch(tx.detach(), rx.detach())
    dry = apply_decision(sent, live, common, rx, inferred, estimate)
    residuals = torch.stack((restored-code, dry-code), -1).masked_fill(~live[..., None, None], 0.)
    with torch.no_grad():
        stats = torch.stack(((ratio.squeeze(-1)*weight).sum(),
                             ((inferred-ratio).abs().squeeze(-1)*weight).sum(),
                             ((estimate/scale-1).square().mean()).sqrt(), 1-(error*weight).sum()))
    return residuals, (tx, ratio, scale), penalty, stats


class EfficiencySamples(PackedSamples):
    """一次读取渲染探针，同时完成带噪误差和干净误伤两份投影及反传。"""
    @torch.no_grad()
    def __init__(self, state, batch, device, common):
        d = common.size(0)
        n, b = state['live'].shape
        # 预留整批双列投影的中间量，避免后续场景常驻后只容得下极小分片。
        reserve = 2*2**30 + 6*batch*b*64*d + 4*n*(b//LOCAL)*d*d
        super().__init__(state, batch, device, foundation=d == 16, reserve=reserve)
        self.gram = common.new_empty(n, b//LOCAL, d, d)
        self.mass = common.new_empty(n, 2)
        start, chunk = 0, batch
        while start < n:
            ids = slice(start, start+chunk)
            j = None
            try:
                j = state['factors'][ids].to(device=device, dtype=common.dtype).mul_(self.scale)
                self.gram[ids], self.mass[ids] = summary_grams(j, self.live[ids], common)
                start += chunk
            except torch.cuda.OutOfMemoryError:
                if chunk == 1:
                    raise
                chunk = max(1, chunk//2)
                print('Gram OOM, reusing cached probes with', chunk, 'blocks', flush=True)
            finally:
                del j
        self.gram_chunk = chunk

    def draw(self, cpu_rng):
        x, live, cue, rows, ids = super().draw(cpu_rng, indices=True)
        return x, live, cue, rows, (self.gram.index_select(0, ids), self.mass.index_select(0, ids))

    @torch.no_grad()
    def response(self, rows, error, variance, chunk=None):
        if self.response_chunk is None and chunk is None:
            first = max(1, len(error)//4)
            self.response_chunk = profile_chunks(
                error.device, self.label, lambda n: self._response(rows, error, variance, n),
                first=first, total=len(error), full_batch=True)
            # 分片只改变求和次序。复用同一批误差检查损失值与反向量，测速不重新抽噪声。
            first = min(first, self.response_chunk)
            ref = self._response(rows, error, variance, first)
            current = super().response(rows, error, variance)
            torch.testing.assert_close(current, ref, rtol=2.e-5, atol=1.e-7)
            return current
        return super().response(rows, error, variance, chunk)

    def _response(self, rows, errors, variance, chunk):
        derivative = torch.empty_like(errors)
        parts = []
        width = errors.size(-2)
        denom = len(errors)*variance
        for idx, e, out in zip(rows.split(chunk), errors.split(chunk), derivative.split(chunk), strict=True):
            j = self.factors.index_select(0, idx.flatten()).to(device=e.device, dtype=e.dtype)
            j.mul_(self.scale)
            projected = torch.bmm(j, e.reshape(-1, width, 2)).reshape(-1, LOCAL, j.size(1), 2)
            joint = projected.sum(1)
            parts.append(joint.square().sum((0, 1)))
            v = joint[:, None].expand_as(projected).reshape(len(j), -1, 2)
            out.copy_(torch.bmm(j.mT, v).view_as(e))
            del j, projected, v, joint
        return torch.stack(parts).sum(0)/denom, derivative.mul_(2/denom)


def step_gradients(model, source, cpu_rng, noise_rng):
    x, live, prefix, rows, grams = source.draw(cpu_rng)
    eps = torch.randn(x.shape, device=x.device, generator=noise_rng)*SIGMA
    residual, choice, penalty, link = paired_errors(model, x, live, prefix, eps, SIGMA**2, noise_rng)
    ideal, benefit, cost = expected_loss(grams, *choice)
    values, derivative = source.response(rows, residual, SIGMA**2)
    # 两份同量纲的风险估计等权。第二份把理想噪声和误判损伤显式分开。
    actual, dry = values.unbind()
    # 反向量已由分片投影计算，显式保留真实目标值，同时避免重复构建探针的大计算图。
    loss = .5*(ideal+values.sum()+((residual-residual.detach())*derivative).sum())
    if penalty is not None:
        norms = calibrated_gradients(model, loss, torch.ones_like(loss), penalty)
    else:
        loss.backward()
        norms = loss.new_zeros(8)
        norms[2] = norm([p.grad for p in model.local.parameters()])
        norms[-1] = norm([p.grad for p in model.parameters()])
    ideal = ideal.detach()
    stats = torch.stack((.5*(actual+ideal+dry), actual, ideal, dry, actual-ideal, benefit, cost))
    return torch.cat((stats, link, norms))
