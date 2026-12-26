"""同一四维观测在两端独立预测基础段的保护子空间。"""
import torch
from torch import nn
from .block_direction import RATIO
from .direction_distillation import orthogonal_frame, overlap
from .direction_gram import quadratic
from .directional_power import RANK, project
from .paired_receiver import WIDTH
from .sibling_geometry import BLOCK


LOCAL = 16
CONDITION = 4
FREE = WIDTH-CONDITION


@torch.no_grad()
def average_projector(frames, visible):
    """单场景等点权，不受特征向量翻转或换序影响。"""
    if frames.shape != (visible.numel(), WIDTH, RANK) or visible.ndim != 1 or not visible.any():
        raise ValueError('训练方向或有效行数错误')
    u = frames[visible].transpose(1, 2).reshape(-1, WIDTH)
    return (u.T @ u).double()/visible.sum()


@torch.no_grad()
def common_basis(projectors):
    # 训练场景等权。最后四列只随块缩放，前十二列内可选择任意四维保护方向。
    matrix = torch.stack(projectors).mean(0)
    if matrix.shape != (WIDTH, WIDTH) or not torch.isfinite(matrix).all():
        raise ValueError('公共投影矩阵无效')
    return torch.linalg.eigh(matrix.double()).eigenvectors.flip(1).float().contiguous()


def pad_blocks(x, counts):
    """每个非空块单独补齐，顺序与实际交付一致。"""
    counts = torch.as_tensor(counts, device=x.device)
    if (counts.ndim != 1 or (counts <= 0).any() or (counts > BLOCK).any()
            or counts.sum() != len(x)):
        raise ValueError('交付块与观测行数不一致')
    mask = torch.arange(BLOCK, device=x.device)[None] < counts[:, None]
    padded = x.new_zeros(*mask.shape, *x.shape[1:])
    padded[mask] = x
    return padded, mask


def features(values, live, variance):
    """扣除本份收包的预计噪声功率，分别归一化每个块的四维条件。"""
    signal = values.masked_fill(~live[..., None], 0.)
    count = live.sum(1, keepdim=True).clamp_min(1)[..., None]
    energy = signal.square().sum((1, 2), keepdim=True)/(CONDITION*count)
    rms = (energy-variance).clamp_min(1.e-10).sqrt()
    return (signal/rms).asinh()


class SharedDirection(nn.Module):
    """仅接收本端基础段码字、已知分块和噪声方差，无跨试次聚合。"""
    def __init__(self, basis):
        super().__init__()
        if basis.shape != (WIDTH, WIDTH):
            raise ValueError('公共正交基尺寸错误')
        self.register_buffer('basis', basis.detach().clone())
        self.register_buffer('axes', torch.eye(FREE)[:RANK].contiguous(), persistent=False)
        self.stem = nn.Sequential(nn.Linear(CONDITION, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.local = self._head()
        self.point = self._head()

    @staticmethod
    def _head():
        head = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, FREE*RANK))
        nn.init.normal_(head[-1].weight, std=.002)
        nn.init.zeros_(head[-1].bias)
        return head

    def forward(self, code, live, variance):
        if code.shape != (*live.shape, WIDTH) or live.ndim != 2 or live.size(1) != BLOCK:
            raise ValueError('方向推断需要按块排列的基础段')
        evidence = code @ self.basis[:, FREE:]
        h = self.stem(features(evidence, live, variance)).masked_fill(~live[..., None], 0.)
        valid = live.unflatten(1, (-1, LOCAL)).sum(2, keepdim=True)
        local = h.unflatten(1, (-1, LOCAL)).sum(2)/valid.clamp_min(1)
        block = h.sum(1, keepdim=True)/valid.sum(1, keepdim=True).clamp_min(1)
        common = self.local(torch.cat((local, block.expand_as(local)), -1))
        change = self.point(torch.cat((h, local.repeat_interleave(LOCAL, 1)), -1))
        rotations = common.repeat_interleave(LOCAL, 1) + change
        subspace = orthogonal_frame(rotations.unflatten(-1, (RANK, FREE)), self.axes)
        return self.basis[:, :FREE] @ subspace


def block_map(code, frame, live, variance=None):
    """训练时以矩阵批量计算与 BlockStretch 相同的变换，variance=None 表示发送。"""
    active = live[..., None]
    x = code.masked_fill(~active, 0.)
    high = project(x, frame)
    return apply_stretch(x, high, live, variance)


def apply_stretch(x, high, live, variance):
    """输入和投影均已排除补齐行。每个物理块独立守恒，接收端从本次观测估幅。"""
    low = x-high
    a = high.square().sum((1, 2), keepdim=True)
    b = low.square().sum((1, 2), keepdim=True)
    if variance is None:
        scale = (1+(RATIO**2-1)*a/(a+b).clamp_min(1.e-20)).sqrt()
        return (RATIO*high+low)/scale
    correction = live.sum(1, keepdim=True)[..., None]*variance
    a = (a-RANK*correction).clamp_min(0.)
    b = (b-(WIDTH-RANK)*correction).clamp_min(0.)
    scale = (1+(1-RATIO**-2)*a/(a/RATIO**2+b).clamp_min(1.e-20)).sqrt()
    return (high/RATIO+low)*scale


def link_loss(model, code, live, target, visible, eps, variance, *, gram=None):
    """对同一份收包计算损失。完整矩阵使用抽块前确定的点权重和方向强弱。"""
    tx = model(code, live, 0.)
    sent = block_map(code, tx, live)
    obs = sent+eps
    rx = model(obs, live, variance)
    restored = block_map(obs, rx, live, variance)
    weight = (visible & live).float()
    weight = weight/weight.sum().clamp_min(1.)
    residual = restored-code
    with torch.set_grad_enabled(gram is None and torch.is_grad_enabled()):
        error = (residual.unsqueeze(-1)*target).sum(-2)
        flat = (weight*error.square().sum(-1)).sum()/(RANK*variance)
    loss = flat
    if gram is not None:
        # 总迹在抽块前固定，不能在当前批次重新分配高斯间的权重。
        loss = quadratic(residual, gram).sum()/(len(code)*variance)
    with torch.no_grad():
        def similarity(a, b):
            return (weight*overlap(a, b)).sum()
        stats = torch.stack((loss.detach(), similarity(tx, target), similarity(rx, target),
                             similarity(tx, rx), similarity(tx, model.basis[:, :RANK])))
        if gram is not None:
            mass = gram.diagonal(dim1=-2, dim2=-1).sum()
            captured = ((gram @ tx)*tx).sum()/mass.clamp_min(1.e-20)
            stats = torch.cat((stats, torch.stack((flat, mass/len(code), captured))))
    return loss, stats
