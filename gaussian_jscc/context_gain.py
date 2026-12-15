"""当前属性端点的分层块增益 JSCC。模型预装，保留三次独立发送和接收端噪声估计。"""
import copy
import math

import torch
from torch import nn

from .center_full_link import gain_signal
from .gain_rounds import GainPrior
from .geometry_reliability import variance_from_copies

VERSION = 'context_gain_v1'
MODES = ('original', 'prior', 'normalized', 'learned')
IDENTITY = ('endpoint', 'coordinate_sha256', 'snapshot_sha256', 'policy_sha256', 'snr_db', 'cost')


class GainNormalizer(nn.Module):
    """只使用训练块的逐层统计量，两端共享相同参数。"""
    def __init__(self, mean, std):
        super().__init__()
        if (mean.shape != (3,) or std.shape != mean.shape or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or not (std > 0).all()):
            raise ValueError('增益统计量无效')
        self.register_buffer('mean', mean.detach().clone())
        self.register_buffer('std', std.detach().clone())

    def encode(self, gains):
        n = gains.shape[1]
        return ((gains.log2()-self.mean[:n])/self.std[:n]).exp2()

    def decode(self, received):
        n = received.shape[1]
        return (received.log2()*self.std[:n]+self.mean[:n]).exp2()


def configure(model, state, mode, plan):
    if (state['version'] != VERSION or mode not in MODES or
            any(state['plan'][k] != plan[k] for k in IDENTITY)):
        raise ValueError('增益模型与属性编码器、坐标基座或协议不匹配')
    device = model.gain_prior.mean.device
    model.gain_normalizer = None
    model.gain_curve.load_state_dict(state['learned'] if mode == 'learned' else state['original'])
    model.gain_prior.load_state_dict(state['old_prior'])
    if mode == 'prior':
        model.gain_prior.load_state_dict(state['moments'])
    if mode in ('normalized', 'learned'):
        model.gain_normalizer = GainNormalizer(**state['moments']).to(device)
        model.gain_prior = GainPrior(torch.zeros(3), torch.ones(3)).to(device)
    model.eval().requires_grad_(False)


def balanced(columns, n, rng):
    if len(columns) != 3 or min(map(len, columns)) < 1:
        raise ValueError('需要三层实际发送的增益样本')
    return torch.stack([x[torch.randint(len(x), (n,), generator=rng, device=x.device)]
                        for x in columns], 1)


def transmit(curve, prior, normalizer, values, db, seed):
    encoded = normalizer.encode(values) if normalizer is not None else values
    table = curve.dictionary()
    signals = torch.stack([gain_signal(encoded, curve, table, seed+i, db) for i in (37, 33, 34)])
    power = variance_from_copies(signals.detach())
    estimated = prior.receive_tensor(signals.mean(0), curve, table, power/3)
    if normalizer is not None:
        estimated = normalizer.decode(estimated)
    return estimated, power


def distortion(errors):
    # 沿用旧增益实验对乘性误差尾部的额外监督，先按档位分别统计。
    mse = errors.square()
    return mse.mean(0)+.05*mse.topk(max(1, len(mse)//50), dim=0).values.mean(0)


@torch.no_grad()
def validate(curve, prior, normalizer, holdout):
    stats = {}
    for i, db in enumerate((5., 7.25, 10., 15.)):
        estimate, power = transmit(curve, prior, normalizer, holdout, db, 30100000+64*i)
        error = (estimate.log2()-holdout.log2()).abs()
        stats[str(db)] = dict(risk=distortion(error).tolist(), log2_mae=error.mean(0).tolist(),
                              log2_p99=error.quantile(.99, dim=0).tolist(), snr_estimate=-10*math.log10(power))
    risk = sum(math.log(max(1e-12, x)) for v in stats.values() for x in v['risk'])/12
    if not math.isfinite(risk):
        raise FloatingPointError('增益验证误差异常')
    return dict(log_risk=risk, by_snr=stats)


def fit(model, train, held, plan, steps, seed):
    if steps <= 0:
        raise ValueError('需要正数训练步数')
    device = train[0].device
    rng = torch.Generator(device=device).manual_seed(seed)
    std, mean = (torch.stack(x) for x in zip(*(torch.std_mean(v.log2()) for v in train)))
    normalizer = GainNormalizer(mean, std)
    unit = GainPrior(torch.zeros_like(mean), torch.ones_like(std))
    curve = copy.deepcopy(model.gain_curve)
    holdout = balanced(held, 1536, rng)
    controls = dict(original=validate(curve, model.gain_prior, None, holdout),
                    prior=validate(curve, GainPrior(mean, std), None, holdout),
                    normalized=validate(curve, unit, normalizer, holdout))
    print('gain controls', {m: v['by_snr']['10.0']['log2_mae'] for m,v in controls.items()}, flush=True)
    optimizer = torch.optim.AdamW(curve.requires_grad_(True).parameters(), lr=.0003, weight_decay=0.)
    records = []
    best = float('inf')
    for step in range(1, steps+1):
        values = balanced(train, 256, rng)
        db = 5.+10.*float(torch.rand((), generator=rng, device=device))
        restored, _ = transmit(curve, unit, normalizer, values, db, 31000000+64*step)
        loss = distortion(restored.log2()-values.log2()).clamp_min(1e-12).log().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(curve.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 200 and step != steps:
            continue
        result = validate(curve, unit, normalizer, holdout)
        records.append(dict(step=step, **result))
        print('gain step', step, result['log_risk'], result['by_snr']['10.0']['log2_mae'], flush=True)
        if result['log_risk'] < best:
            best, best_step = result['log_risk'], step
            trained = copy.deepcopy(curve.state_dict())
    controls['learned'] = next(v for v in records if v['step'] == best_step)
    # 锁定收发方案后再看图像质量。保留初始方案作为回退候选。
    mode = min(MODES, key=lambda k: controls[k]['log_risk'])
    state = dict(version=VERSION, plan=plan, moments=normalizer.state_dict(),
                 old_prior=copy.deepcopy(model.gain_prior.state_dict()),
                 original=copy.deepcopy(model.gain_curve.state_dict()), learned=trained, selected=mode, step=best_step)
    report = dict(selected=mode, step=best_step, mean=mean.tolist(), std=std.tolist(),
                  old_mean=model.gain_prior.mean.tolist(), old_std=model.gain_prior.std.tolist(),
                  validation=controls, history=records)
    return state, report
