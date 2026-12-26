"""用已知方向诊断 16 点小组的均值与差异分开保护时的损失。"""
import torch

from .block_direction import BlockStretch, pool_frames
from .block_direction_replay import energy_by_group
from .directional_power import RANK, project
from .independent_direction import LOCAL


class MeanResidualStretch(BlockStretch):
    """均值和去均值信号在行空间正交，共用原交付块的能量与尺度估计。"""

    def __init__(self, segment, local, common):
        super().__init__(segment, local)
        if common.shape != local.shape[1:] or common.device != local.device or not len(local):
            raise ValueError('公共方向需要和非空的局部方向同维')
        self.common = common.double()
        self.groups = segment.groups(LOCAL)
        self.sizes = torch.bincount(self.groups)
        starts = self.sizes.cumsum(0)-self.sizes
        if not torch.equal(local, local[starts[self.groups]]):
            raise ValueError('同组的所有行必须共用一套差异方向')

    def means(self, x):
        """只统计实际交付的行，每块的最后一组按真实行数求均值。"""
        sums = x.new_zeros(*x.shape[:-2], len(self.sizes), x.size(-1))
        return sums.index_add_(-2, self.groups, x)/self.sizes[:, None]

    def _parts(self, x):
        if x.ndim not in (2, 3) or x.shape[-2:] != self.frame.shape[:2]:
            raise ValueError('接收向量与当前增量段不匹配')
        x = x.double()
        mean = self.means(x)
        residual = x-mean[..., self.groups, :]
        # n 行的高增益空间共 r + (n-1)r = nr 维，仍可使用原按块扣噪公式。
        high = project(mean, self.common)[..., self.groups, :] + project(residual, self.frame)
        return high, x-high

    def mean_cue(self, observed):
        """仅从本次收包提取公共线索，仍带有块尺度，方向不受该尺度影响。"""
        m = self.means(observed.double())
        return m+(1/self.ratio-1)*project(m, self.common)


@torch.no_grad()
def split_signals(common, z, noise, variance, segment, teacher, valid):
    """共用原始收包和噪声。局部基由训练相机的雅可比投影合成，收发两端均已知。"""
    if (noise.ndim != 3 or noise.shape[1:] != z.shape or not len(noise)
            or common.shape != (z.size(-1), RANK)):
        raise ValueError('基础段维度或试次数错误')
    local = pool_frames(teacher.cpu(), valid.cpu(), segment.groups(LOCAL).cpu()).to(z.device)
    split = MeanResidualStretch(segment, local, common)
    before = energy_by_group(z, segment)
    mu = split.means(z.double())
    sizes = split.sizes
    mass = sizes*mu.square().sum(-1)
    audit = dict(groups=len(sizes), sizes=sizes.bincount(minlength=LOCAL+1).tolist(),
                 mean_energy_fraction=float(mass.sum()/before.sum().clamp_min(1.e-30)))
    finite, noisy = dict(natural=z[None]), dict(natural=z[None]+noise)
    for label, layer in (
            ('common', BlockStretch(segment, common.expand(len(z), -1, -1))),
            ('local16', BlockStretch(segment, local)), ('split16', split)):
        sent, factor = layer.send(z)
        drift = float(((energy_by_group(sent, segment)-before)/before.clamp_min(1.e-30)).abs().max())
        clean, _ = layer.receive(sent, 0.)
        if not drift < 2.e-6 or not torch.allclose(clean, z, atol=2.e-6, rtol=2.e-6):
            raise ValueError(f'{label} 的块功率或有限无噪声恢复异常')
        finite[label] = clean[None]
        noisy[label] = torch.empty_like(noise)
        scale_errors, cue_cos = [], []
        for i, eps in enumerate(noise):
            obs = sent+eps
            noisy[label][i], scale = layer.receive(obs, variance)
            scale_errors.append((scale/factor-1).square().mean())
            if layer is split:
                # 只作诊断。接收端解析均值不读取发送端的功率系数或真实均值。
                cue = split.mean_cue(obs)
                cue_cos.append(torch.nn.functional.cosine_similarity(mu, cue, dim=-1))
        audit[label] = dict(peak_group_energy_error=drift, finite_max_abs=float((clean-z).abs().max()),
                            relative_scale_rmse=float(torch.stack(scale_errors).mean().sqrt()))
        if cue_cos:
            mask = (sizes == LOCAL) & (mass > 0)
            audit[label]['full_groups_with_signal'] = int(mask.sum())
            if mask.any():
                cos = torch.stack(cue_cos)[:, mask]
                audit[label]['mean_cue_cosine'] = float(cos.mean())
                audit[label]['mean_cue_cosine_p10'] = float(cos.quantile(.1))
    return finite, noisy, audit
