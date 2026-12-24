"""训练相机的整场投影、当前接收链的雅可比回传和逐次方向梯度校准。"""
from itertools import accumulate
import math

import torch

from .codec import channel
from .codeword_sensitivity import pixel_probes
from .data import to_raw
from .directional_supervision import VIEWS, selected_steps
from .sensitive_subspace import GAIN, RANK, project, transform


VERSION = 'q1_sensitive_subspace_v1'
OBJECTIVE = ' + per-update calibrated paired direction alignment and projected noise on selected AWGN steps'
GROUPS = 8
HEAD_RATIO = 1.
ENCODER_RATIO = .2


def protocol(schedule, count, *, head_only=False):
    from .attribute_context_layout import context_visits
    counts = {}
    for phase in schedule:
        visits = context_visits(phase['uniform_awgn_steps']//count, phase['uniform_finite_steps']//count)
        steps = selected_steps(visits, count, dynamic=True)
        mixed = sum(visits[(s-1)//count][1] for s in steps)
        counts[phase['phase']] = dict(total=len(steps), uniform=len(steps)-mixed, retention=mixed)
    settings = dict(version=VERSION, rank=RANK, amplitude=GAIN, energy='per active Gaussian after RMS',
                receiver='independent basis from received q1 energy, local geometry and nominal SNR',
                teacher='training RGB projection at frozen clean attributes in bootstrap, online in render',
                cached_groups=GROUPS, views_per_probe=VIEWS, updates=counts, stride_global_awgn=2,
                calibration='recompute both norms on every selected update after complete replay',
                head_ratio=HEAD_RATIO, encoder_ratio=ENCODER_RATIO,
                head_loss='alignment + projected noise', encoder_loss='projected noise')
    if head_only:
        settings.update(head_only=True, encoder_ratio=0., encoder_loss=None,
                        calibration='recompute head gradient norms on every selected update after complete replay')
    return settings


class AttributeProbes:
    """按与 sample_blocks 相同的顺序存储原始 59 维高斯属性的整场投影梯度。"""

    def __init__(self, lengths, probes, names):
        self.offsets = [0, *accumulate(lengths)]
        if len(probes) != len(names) or any(t.shape != (self.offsets[-1], 59) for t in probes):
            raise ValueError('方向监督缓存与场景块不匹配')
        self.probes, self.names = probes, names

    @classmethod
    @torch.no_grad()
    def build(cls, model, scene, cache, path, semantic_id, seed):
        cams = scene.cameras
        if len(cams) < VIEWS:
            raise ValueError('方向监督需要至少四个训练视角')
        device = next(model.parameters()).device
        order = torch.Generator().manual_seed(seed)
        indices = []
        while len(indices) < GROUPS*VIEWS:
            indices.extend(torch.randperm(len(cams), generator=order).tolist())
        sets = [[cams[k] for k in indices[i:i+VIEWS]] for i in range(0, GROUPS*VIEWS, VIEWS)]
        names = [[str(c.image_name) for c in group] for group in sets]
        held = {str(c.image_name) for c in scene.val_cameras + scene.test_cameras}
        if any(held.intersection(group) for group in names):
            raise ValueError('方向缓存抽到了验证或测试视角')
        lengths = [len(t) for t in cache['blocks']]
        key = dict(version=VERSION, seed=seed, semantic=semantic_id, scene=scene.record['fingerprint'],
                   cameras=scene.record['camera_fingerprints']['train'], names=names, lengths=lengths)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            start = 59 + model.cfg.latent_dim
            raw = torch.cat([to_raw(t[..., start:][ids >= 0].to(device), scene.geometry, model)
                             for t, ids in zip(cache['training_batches'], scene.group_ids, strict=True)])
            rng = torch.Generator(device=device).manual_seed(seed+1)
            probes = []
            for group in sets:
                v = pixel_probes(raw, group, scene, 1, rng)[0]
                if not torch.isfinite(v).all() or not v.any():
                    raise ValueError('整场渲染方向投影异常')
                probes.append(v.cpu())
            tmp = path.with_suffix('.tmp')
            torch.save(dict(key=key, probes=probes), tmp)
            tmp.replace(path)
            del probes, raw
        saved = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        if saved['key'] != key:
            raise ValueError('语义权重、场景、视角或块顺序变化，不能复用方向缓存')
        return cls(lengths, saved['probes'], names)

    def sample(self, indices, keep, seed):
        # 先按抽中的原块取梯度，再按本次保留点过滤。末块长度和空槽不改变后续偏移。
        idx = int(torch.randint(len(self.probes), (), generator=torch.Generator().manual_seed(seed)))
        v = self.probes[idx]
        rows = []
        for i, mask in zip(indices, keep, strict=True):
            part = v[self.offsets[i]:self.offsets[i+1]]
            rows.append(part[mask[:len(part)]])
        return torch.cat(rows), self.names[idx]


def inject(params, extra, target):
    """只使用本次更新的两份梯度，不读取之前的损失系数。"""
    pairs = [(p, g) for p, g in zip(params, extra, strict=True) if p.grad is not None]
    main = torch.cat([p.grad.flatten() for p, _ in pairs])
    aux = torch.cat([g.flatten() for _, g in pairs])
    a, b = torch.stack((main.norm(), aux.norm())).tolist()
    if not math.isfinite(a+b):
        raise FloatingPointError('非有限方向梯度')
    if not a or not b:
        return dict(target=target, main_norm=a, auxiliary_norm=b, ratio=0., skipped=True)
    weight = target*a/b
    for p, g in pairs:
        p.grad.add_(g, alpha=weight)
    actual = torch.cat([p.grad.flatten() for p, _ in pairs])-main
    ratio, cosine = torch.stack((actual.norm()/a, torch.dot(main/a, actual/actual.norm()))).tolist()
    if not math.isclose(ratio, target, rel_tol=1.e-4):
        raise FloatingPointError(f'方向梯度实际比例 {ratio} 偏离目标 {target}')
    return dict(target=target, main_norm=a, auxiliary_norm=b, weight=weight, ratio=ratio,
                cosine=cosine, added_norm=ratio*a, skipped=False)


class SubspaceUpdate:
    """独立抽取第二份 AWGN。分离辅助分支时，主重建路径仍通过保护层更新编码器。"""

    def __init__(self, model, snr, seed, *, task=None, scene=None, cameras=None, sample=None, head_only=False):
        self.task, self.scene, self.snr = task, scene, snr
        self.layer = model.protection[0]
        self.head = tuple(self.layer.parameters())
        self.encoder = tuple(model.encoders[0].parameters()) + tuple(model.attribute_context[0].sender.parameters())
        self.head_only = head_only
        self.params = self.head if head_only else self.head + self.encoder
        self.grads = [torch.zeros_like(p) for p in self.params]
        self.rng = torch.Generator(device=self.head[0].device).manual_seed(seed)
        self.offset = 0
        self.sums = self.head[0].new_zeros(11, dtype=torch.float64)
        if sample is not None:
            self.probe, self.names = sample
        else:
            order = torch.randperm(len(cameras), generator=torch.Generator().manual_seed(seed))
            self.cameras = [cameras[i] for i in order[:VIEWS].tolist()]
            self.names = [str(c.image_name) for c in self.cameras]

    def backward_scene(self, points):
        result = self.task.backward_scene(points)
        self.probe = pixel_probes(points, self.cameras, self.scene, 1, self.rng)[0]
        return result

    def observe(self, raw, q, wire, *, q1_chunks=None):
        v = self.probe[self.offset:self.offset+len(raw)].to(raw)
        self.offset += len(raw)
        g, = torch.autograd.grad(raw, wire['canonical_received'], v, retain_graph=True)
        active = q > 0
        g = g.detach().masked_fill(~active.unsqueeze(-1), 0.)
        z, graph = wire['canonical'], wire['direction_graph']
        if self.head_only:
            z = z.detach()
        parts = (len(z),) if q1_chunks is None else q1_chunks
        noise = torch.zeros_like(z)
        noise[active] = torch.cat([channel(torch.zeros_like(x[a]), self.snr, 'awgn', self.rng)
                                   for x, a in zip(z.split(parts), active.split(parts), strict=True)])
        tx = self.layer.basis(z, graph, active, self.snr)
        sent = transform(z, tx)
        obs = sent + noise
        rx = self.layer.basis(obs, graph, active, self.snr)
        error = transform(obs, rx, inverse=True)-z
        gt, gr = project(g, tx), project(g, rx)
        trace = g.square().sum()
        alignment = trace - (gt*gr).sum()
        sigma2 = 10**(-self.snr/10)/2
        def projected(value):
            return (value*g).sum(-1).square().sum()
        projected_error = projected(error)
        # 两项共用整步的敏感度总和。常数分母在动态校准时约掉，不对每块单独归一化。
        head_grads = torch.autograd.grad(alignment, self.head, retain_graph=True)
        both = torch.autograd.grad(projected_error/sigma2, self.params, retain_graph=True)
        with torch.no_grad():
            for buf, grad in zip(self.grads, both, strict=True):
                buf.add_(grad)
            for buf, grad in zip(self.grads[:len(self.head)], head_grads, strict=True):
                buf.add_(grad)
            before = project(z, tx).square().sum()
            after = project(sent, tx).square().sum()
            self.sums.add_(torch.stack((trace, alignment, gt.square().sum(), gr.square().sum(),
                                        (gt-gr).square().sum(), projected_error, projected(noise),
                                        projected(transform(obs, tx, inverse=True)-z),
                                        before, after, z.square().sum())).double())

    def finish(self):
        if self.offset != len(self.probe):
            raise RuntimeError('整场投影梯度与重放点数不一致')
        trace, align, tx, rx, mismatch, error, plain, exact, before, after, power = self.sums.tolist()
        if not all(math.isfinite(x) for x in self.sums.tolist()):
            raise FloatingPointError('方向监督诊断出现非有限值')
        split = len(self.head)
        head = inject(self.head, self.grads[:split], HEAD_RATIO)
        if self.head_only:
            main = torch.stack([p.grad.square().sum() for p in self.encoder if p.grad is not None]).sum().sqrt()
            encoder = dict(enabled=False, target=0., ratio=0., main_norm=float(main), added_norm=0.,
                           auxiliary_norm=0., weight=0., cosine=None, skipped=True)
        else:
            encoder = inject(self.encoder, self.grads[split:], ENCODER_RATIO)
        return dict(head=head, encoder=encoder, views=self.names,
                    alignment_loss=align/trace if trace else None,
                    noise_loss=error/(trace*10**(-self.snr/10)/2) if trace else None,
                    tx_coverage=tx/trace if trace else None, rx_coverage=rx/trace if trace else None,
                    mismatch=mismatch/trace if trace else None, projected_noise_ratio=error/plain if plain else None,
                    shared_basis_noise_ratio=exact/plain if plain else None,
                    predicted_energy_before=before/power if power else None,
                    predicted_energy_after=after/power if power else None,
                    predicted_energy_transfer=(after-before)/power if power else None)
