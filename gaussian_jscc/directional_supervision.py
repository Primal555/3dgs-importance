"""训练相机上的在线渲染敏感度。一次整场投影，分块重放并累计保护层梯度。"""
import math

import torch

from .codec import channel
from .codeword_sensitivity import pixel_probes
from .directional_protection import LOG_LIMIT, ROUNDS


STRIDE = 8
VIEWS = 4
RATIO = .2
GLOBAL_AWGN_STRIDE = 2
DYNAMIC_RATIO = 1.
OBJECTIVE = ' + calibrated directional error on selected AWGN render updates'
WIRE_TARGET = 'detached normalized increment before protection, repair after inverse'


def selected_visits(visits):
    noisy = [i for i, (finite, _) in enumerate(visits, 1) if not finite]
    return set(noisy[::STRIDE])


def selected_steps(visits, scenes, *, dynamic=False):
    """按完整渲染轮换确定从 1 开始的步号，断点续训保持原来的奇偶顺序。"""
    if dynamic:
        noisy = [i*scenes+j+1 for i, (finite, _) in enumerate(visits) if not finite
                 for j in range(scenes)]
        return set(noisy[::GLOBAL_AWGN_STRIDE])
    return {(i-1)*scenes+j+1 for i in selected_visits(visits) for j in range(scenes)}


def protocol(visits, scenes, *, block_power=False, dynamic=False):
    selected = selected_steps(visits, scenes, dynamic=dynamic)
    mixed = sum(visits[(step-1)//scenes][1] for step in selected)
    schedule = (dict(stride_global_awgn=GLOBAL_AWGN_STRIDE, gradient_ratio=DYNAMIC_RATIO,
                     calibration='per selected update on protection parameters before gradient clipping')
                if dynamic else dict(stride_per_scene=STRIDE, gradient_ratio=RATIO,
                                     calibration='first selected render update per tier, fixed across scenes and resume'))
    return dict(version='directional_block_coupling_v1' if block_power else 'directional_coupling_v1',
                rounds=ROUNDS, log_limit=LOG_LIMIT, hidden=[32, 32],
                energy=('per original block and increment, each coupling preserves both half energies'
                        if block_power else 'per active Gaussian and increment after block RMS'),
                receiver='tied inverse on received increment before wire repair, no extra symbols',
                teacher='training RGB random projection through full decoder to pre-repair input',
                noise='independent AWGN for directional error, detached clean code and teacher',
                views_per_probe=VIEWS, uniform_updates=len(selected)-mixed, mixed_updates=mixed, **schedule)


class DirectionalUpdate:
    """主损失保留完整收发梯度。方向损失只更新当前段的正逆变换共用参数。"""

    def __init__(self, task, model, tier, scene, cameras, snr, seed, calibration):
        self.task, self.scene, self.snr = task, scene, snr
        self.tier = tier
        self.layer = model.protection[tier-1]
        self.lo, self.hi = model.prefix_widths[tier-1:tier+1]
        self.params = tuple(self.layer.parameters())
        self.calibration = calibration
        order = torch.randperm(len(cameras), generator=torch.Generator().manual_seed(seed))
        self.cameras = [cameras[i] for i in order[:VIEWS].tolist()]
        self.rng = torch.Generator(device=self.params[0].device).manual_seed(seed)
        self.offset = 0
        self.grad = [torch.zeros_like(p) for p in self.params]
        self.sums = self.params[0].new_zeros(7, dtype=torch.float64)

    def backward_scene(self, points):
        loss = self.task.backward_scene(points)
        self.probe = pixel_probes(points, self.cameras, self.scene, 1, self.rng)[0]
        return loss

    def observe(self, raw, q, wire, *, q1_chunks=None):
        # 只在 full_scene_step 的有梯度重放中调用。偏移按所有保留点推进。
        v = self.probe[self.offset:self.offset+len(raw)]
        self.offset += len(raw)
        if 'canonical_received' not in wire or wire['canonical_received'].size(-1) < self.hi:
            return
        observed = wire['canonical_received']
        g, = torch.autograd.grad(raw, observed, v, retain_graph=True)
        live = q >= self.tier
        g = g[..., self.lo:self.hi][live].detach()
        segment = wire['canonical'][..., self.lo:self.hi].detach()
        z = segment if self.layer.block_power else segment[live]
        # 主路径的 AWGN 用于求 J。独立抽取 n，避免用同一噪声选择和评估敏感方向。
        # 两组按相同行序抽噪声。块内调配时正逆变换都保留原始块，空槽保持为零。
        if q1_chunks is None:
            n = channel(torch.zeros_like(g), self.snr, 'awgn', self.rng)
        else:
            # 各原批次的删点数可能不同，独立方向探针也按原来的形状消耗随机数。
            n = torch.cat([channel(torch.zeros_like(part[keep]), self.snr, 'awgn', self.rng)
                           for part, keep in zip(segment.split(q1_chunks), live.split(q1_chunks))])
        if self.layer.block_power:
            noise = torch.zeros_like(z)
            noise[live] = n
        else:
            noise = n
        received = self.layer(z) + noise

        def active(t):
            return t[live] if self.layer.block_power else t

        error = active(self.layer.inverse(received) - z)

        def projection(diff):
            return (diff*g).sum(-1).square().sum()

        loss = projection(error)
        grads = torch.autograd.grad(loss, self.params)
        with torch.no_grad():
            for dest, grad in zip(self.grad, grads):
                dest.add_(grad)
            # 理想条件只参与诊断。主接收端和损失始终使用实际带噪观测。
            ideal = active(self.layer.ideal_conditions(z, received) - z)
            radial = torch.nn.functional.normalize(active(z), dim=-1)
            self.sums.add_(torch.stack((loss, projection(n), projection(ideal), projection(radial),
                                        g.square().sum(), n.square().sum(), error.square().sum())).double())

    def finish(self):
        if self.offset != len(self.probe):
            raise RuntimeError('渲染敏感度与解码重放的行数不一致')
        unit, plain, ideal, radial, trace, noise, error = self.sums.tolist()
        if not all(math.isfinite(x) for x in (unit, plain, ideal, radial, trace, noise, error)):
            raise FloatingPointError('非有限方向监督')
        def vector(grads):
            return torch.cat([g.flatten() for g in grads]).double()

        main = vector(p.grad for p in self.params)
        auxiliary = vector(self.grad)
        main_norm = float(main.norm())
        unit_norm = float(auxiliary.norm())/self.offset
        if not (main_norm > 0 and unit_norm > 0 and math.isfinite(main_norm+unit_norm)):
            raise FloatingPointError('保护参数的梯度无法校准')
        target = self.calibration.get('target_ratio')
        if target is not None:
            weight = target*main_norm/unit_norm
        else:
            if 'weight' not in self.calibration:
                self.calibration.update(weight=RATIO*main_norm/unit_norm, main_norm=main_norm, unit_norm=unit_norm)
            weight = self.calibration['weight']
        for p, grad in zip(self.params, self.grad):
            p.grad.add_(grad, alpha=weight/self.offset)
        ratio = weight*unit_norm/main_norm
        diagnostics = {}
        if target is not None:
            # 直接测量写入 .grad 的增量，避免只记录由公式推导的目标值。
            delta = vector(p.grad for p in self.params) - main
            ratio, cosine = torch.stack((delta.norm()/main_norm,
                                         torch.nn.functional.cosine_similarity(main, delta, dim=0, eps=1e-30))).tolist()
            diagnostics = dict(target_ratio=target, gradient_cosine=cosine)
        return dict(weight=weight, loss=unit/self.offset, weighted_loss=weight*unit/self.offset,
                    main_norm=main_norm, unit_norm=unit_norm, gradient_ratio=ratio, **diagnostics,
                    projected_noise_ratio=unit/plain if plain else None,
                    ideal_condition_ratio=ideal/plain if plain else None,
                    radial_sensitivity_share=radial/trace if trace else None,
                    total_noise_ratio=error/noise if noise else None,
                    views=[str(c.image_name) for c in self.cameras])
