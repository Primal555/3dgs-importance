"""第 4～8 层的第三轮直接编码有符号位移。接收端比较一组共享量程下的联合似然。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .detail_reliability import offset_classes
from .relative_local import LocalBasis


RANGE_COUNT = 5
CANDIDATES = 16


def range_centroids(obs, refs, grid, power, mu, std, count=RANGE_COUNT):
    """把完整后验按概率等分，返回各段的条件均值。保留尾部，均值与原接收器一致。"""
    score = (obs @ refs.T)*(2./power) - .5*((grid-mu[:, None])/std[:, None]).square()
    mass = score.softmax(-1)
    cdf = mass.cumsum(1)
    moment = (mass*grid).cumsum(1)
    boundaries = torch.arange(1, count, device=obs.device, dtype=mass.dtype).div(count)
    upper = boundaries.expand(len(mass), -1).contiguous()
    idx = torch.searchsorted(cdf, upper).clamp_max(len(grid)-1)
    integral = moment.gather(1, idx) - (cdf.gather(1, idx)-upper)*grid[idx]
    nodes = torch.diff(torch.cat((moment.new_zeros(len(mass), 1), integral, moment[:, -1:]), 1), dim=1)
    return mass @ grid, (nodes*count).clamp(grid[0], grid[-1])


@torch.no_grad()
def prefix_candidates(obs, refs, values, prior, power, context, local, tree, *, return_indices=False):
    """前两轮只支持归一化位移。第三轮的观测不能用旧的归一化码表解释。"""
    labels = offset_classes(values)
    bias = local(context[:, :31]) + tree(context)
    logits = (obs @ refs.T)*(2./power) + prior + bias[:, labels]
    top, ids = logits.topk(min(CANDIDATES, len(values)), dim=1)
    result = 2.*values[ids]-1., top.log_softmax(1)
    return (*result, ids) if return_indices else result


class AbsoluteTail(nn.Module):
    """一层一个网络，三个轴共享。输出一对单位能量的 I/Q。"""

    def __init__(self):
        super().__init__()
        self.basis = nn.Linear(1, 24)
        self.phase = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 1))
        # 不同尺度的正弦特征从约 0.02～2 弧度每格起步，频率和相位均参与训练。
        with torch.no_grad():
            self.basis.weight.copy_(torch.logspace(-1.7, .3, 24)[:, None])
            self.basis.bias.uniform_(-math.pi, math.pi)
            self.phase[-1].weight.normal_(std=.55)
        self.calibrate = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.calibrate[-1].weight)
        nn.init.constant_(self.calibrate[-1].bias, 0.)

    def encode(self, cells):
        if isinstance(self.basis, LocalBasis):
            phase = self.basis(cells, self.phase)
        else:
            feature = torch.sin(self.basis(cells.unsqueeze(-1)))
            phase = self.phase(feature).squeeze(-1)
        return torch.stack((phase.cos(), phase.sin()), -1)

    def forward(self, signal, units, logprob, ranges, power):
        """按同层每 32 个三维位移分组，末组按真实个数汇总。只读取收包结果。"""
        n = len(signal)//3
        if (signal.shape != (3*n, 2) or ranges.shape != ((n+31)//32, 3, RANGE_COUNT)
                or logprob.shape != units.shape or len(units) != 3*n or not power > 0):
            raise ValueError('共享量程与位移候选未对齐')
        scale = ranges.exp2().repeat_interleave(32, 0)[:n].flatten(0, 1)
        cells = units[:, :, None]*scale[:, None, :]
        z = self.encode(cells)
        # 每个候选的单位功率相同。对每个量程分别累加有噪 I/Q 的证据。
        likelihood = (z*signal[:, None, None, :]).sum(-1)*(2./power)
        features = torch.stack((logprob[:, 0].exp(), ranges.std(-1).repeat_interleave(32, 0)[:n].flatten(),
                                signal.new_full((len(signal),), math.log10(power))), dim=1)
        confidence, shared = self.calibrate(features).sigmoid().unbind(1)
        score = logprob[:, :, None] + 2.*confidence[:, None, None]*likelihood
        expectation = (score.softmax(1)*cells).sum(1)
        evidence = score.logsumexp(1)
        # 自身观测计一次。其余节点共同支持同轴量程，可靠性由接收端学习。
        votes = evidence*shared[:, None]
        total = F.pad(votes.view(n, 3, -1), (0, 0, 0, 0, 0, (-n) % 32))
        total = total.view(-1, 32, 3, RANGE_COUNT).sum(1)
        others = total.repeat_interleave(32, 0)[:n].flatten(0, 1)-votes
        posterior = (evidence+others).softmax(1)
        return ((expectation*posterior).sum(1)/65535.).view(-1, 3)


class RelativeChannel(nn.Module):
    def __init__(self, local_grid=None):
        super().__init__()
        self.levels = nn.ModuleList(AbsoluteTail() for _ in range(5))
        if local_grid is not None:
            # 保持相同种子下的相位网络和接收端校准网络逐参数一致。
            for layer, spec in zip(self.levels, local_grid, strict=True):
                layer.basis = LocalBasis(**spec)

    def transmit(self, j, difference):
        if j not in range(3, 8):
            raise ValueError('第三轮实际位移只接管第 4～8 层')
        return self.levels[j-3].encode(difference*65535.)
