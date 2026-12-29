"""每次带噪更新都在线测量当前接收链对码字的敏感度。"""
import math

import torch

from .block_direction import RATIO
from .coordinated_direction import FIXED
from .efficient_direction import mismatch
from .efficiency_objective import apply_decision
from .joint_direction import LOCAL, protocol
from .mean_direction_model import grouped


def projection(x, rng):
    signs = torch.empty_like(x).bernoulli_(.5, generator=rng).mul_(2).sub_(1)
    return signs / math.sqrt(x[0].numel())


def protection_loss(wire, layer, grad, variance):
    """单个随机投影对应一个雅可比行。整组共同投影保留点间交叉项。"""
    layout, code, sent, axes, scale, count, tx, ratio = wire['direction_tx']
    rx_axes, estimate, rx = wire['direction_rx']
    live = layout.live
    common = layer.basis[:, :layer.rank]
    # 前缀总敏感度只参与归一化。只求本次增量选择方向和归一化的代价。
    g = grad.detach()
    norm = g.norm(dim=-1, keepdim=True).clamp_min(1.e-12)
    g = g[..., -layer.width:] / (norm if layer.stage == 1 else norm.sqrt())
    j = layout.pack(g)
    x, mu, _ = grouped(j, live)
    m = live.unflatten(1, (-1, LOCAL)).unsqueeze(-1)
    delta = (x - mu.unsqueeze(2)).masked_fill(~m, 0.)
    total = x.square().sum((2, 3))
    fixed = (1-RATIO**-2)*count.squeeze(-1)*(mu @ common).square().sum(-1)
    benefit = (1-FIXED**-2)*(delta @ axes).square().sum((2, 3))
    ideal = (total-fixed-benefit)*scale.square().unsqueeze(1)
    # 接收决策来自本次带噪收包。将同一决策用于干净发送波形，隔离逆变换误伤。
    dry = apply_decision(sent, live, common, rx_axes, ratio, estimate)
    damage = ((dry-code)*j).unflatten(1, (-1, LOCAL)).sum((2, 3)).square()/variance
    valid = count.squeeze(-1) > 1
    gap = mismatch(tx, rx)*valid
    # 使用同组的敏感度作权重，使三项共用一个量纲。分片间直接累加，最后只标定一次。
    loss = (ideal + damage + total*gap).sum()
    with torch.no_grad():
        energy = code.square().sum((1, 2))
        sent_power = sent.square().sum((1, 2))
        drift = ((sent_power-energy).abs()/energy.clamp_min(1.e-20)).max()
        def protected_energy(z):
            data, mean, _ = grouped(z, live)
            diff = (data-mean.unsqueeze(2)).masked_fill(~m, 0.)
            return (count.squeeze(-1)*(mean @ common).square().sum(-1) +
                    (diff @ axes).square().sum((2, 3))).sum()
        transfer = protected_energy(sent)-protected_energy(code)
        stats = torch.stack((total.sum(), ideal.sum(), damage.sum(), gap.sum(), valid.sum(),
                             energy.sum(), transfer, ((estimate/scale-1).square()*(energy > 0)).sum(),
                             (energy > 0).sum(), drift))
    return loss, stats


class JointDirectionUpdate:
    """主损失沿收发链反传。额外方向梯度只对当前保护层求导。"""

    def __init__(self, model, stage, snr, seed, *, task=None, cameras=None, scene=None):
        self.layer = model.protection[stage-1]
        self.params = tuple(self.layer.parameters())
        self.grads = [torch.zeros_like(p) for p in self.params]
        self.stats = self.params[0].new_zeros(10, dtype=torch.float64)
        self.rng = torch.Generator(device=self.params[0].device).manual_seed(seed)
        self.variance = 10**(-snr/10)/2
        self.task, self.scene, self.offset = task, scene, 0
        self.cameras = []
        if task is not None:
            order = torch.randperm(len(cameras), generator=torch.Generator().manual_seed(seed))
            self.view_ids = sorted(order[:4].tolist())
            self.cameras = [cameras[i] for i in self.view_ids]

    def observe_image(self, index, image, points):
        if index in self.view_ids:
            signs = torch.empty_like(image).bernoulli_(.5, generator=self.rng).mul_(2).sub_(1)
            signs.mul_(1/math.sqrt(image.numel()*len(self.view_ids)))
            v, = torch.autograd.grad(image, points, signs, retain_graph=True)
            self.probe.add_(v)

    def backward_scene(self, points):
        self.probe = torch.zeros_like(points)
        self.task.image_probe = self.observe_image
        try:
            return self.task.backward_scene(points)
        finally:
            self.task.image_probe = None

    def observe(self, raw, wire, *, attributes=None, responses=None):
        if self.task is None:
            black, white = responses
            targets = (attributes, black, white)
            vectors = tuple(projection(t, self.rng)*w for t, w in zip(targets, (1., 2**-.5, 2**-.5)))
        else:
            targets = (raw,)
            vectors = (self.probe[self.offset:self.offset+len(raw)],)
            self.offset += len(raw)
        g, = torch.autograd.grad(targets, wire['canonical_received'], vectors, retain_graph=True)
        objective, stats = protection_loss(wire, self.layer, g, self.variance)
        extra = torch.autograd.grad(objective, self.params, retain_graph=True)
        for total, part in zip(self.grads, extra):
            total.add_(part)
        self.stats[:-1].add_(stats[:-1])
        self.stats[-1] = torch.maximum(self.stats[-1], stats[-1].double())

    @torch.no_grad()
    def finish(self):
        if self.task is not None and self.offset != len(self.probe):
            raise ValueError('渲染探针与回放保留点数量不同')
        target = protocol()['auxiliary_ratio']
        main = torch.cat([p.grad.flatten() for p in self.params])
        aux = torch.cat([g.flatten() for g in self.grads])
        a, b = main.norm(), aux.norm()
        weight = torch.where((a > 0) & (b > 0), target*a/b.clamp_min(1.e-30), 0.)
        for p, extra in zip(self.params, self.grads):
            p.grad.add_(extra*weight)
        added = torch.cat([p.grad.flatten() for p in self.params])-main
        def norms(x, y):
            nx, ny = x.norm(), y.norm()
            return (nx, ny, ny/nx.clamp_min(1.e-30),
                    torch.dot(x, y)/(nx*ny).clamp_min(1.e-30))
        # 公共正交基与局部方向头分别记录。校准使用完整保护模块的梯度。
        cut = self.layer.rotation.numel()
        if self.params[0] is not self.layer.rotation:
            raise RuntimeError('公共基参数顺序改变')
        values = torch.stack((weight, *norms(main, added), *norms(main[:cut], added[:cut]),
                              *norms(main[cut:], added[cut:]))).double()
        data = torch.cat((self.stats, values)).tolist()
        total, ideal, damage, gap, valid, energy, transfer, error, blocks, drift, w, *metrics = data
        if not all(map(math.isfinite, data)) or drift > 4.e-6:
            raise FloatingPointError(f'方向保护的梯度或块能量异常 {data}')
        record = dict(weight=w, target=target, ideal_ratio=ideal/max(total, 1.e-20),
                      clean_damage_ratio=damage/max(total, 1.e-20), overlap=1-gap/max(valid, 1),
                      transferred=transfer/max(energy, 1.e-20), scale_rmse=math.sqrt(error/max(blocks, 1)),
                      energy_error_max=drift, probe_views=[str(c.image_name) for c in self.cameras])
        keys = ['main_norm', 'added_norm', 'ratio', 'cosine']
        record.update(zip([prefix+k for prefix in ('', 'basis_', 'local_') for k in keys], metrics))
        if record['added_norm'] and abs(record['ratio']-target) > 1.e-4:
            raise FloatingPointError('本次方向辅助梯度比例与目标不一致')
        return record
