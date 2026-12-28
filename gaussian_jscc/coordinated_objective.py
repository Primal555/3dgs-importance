"""对新增段的渲染响应求精确梯度，逐次校准方向一致性监督。"""
import torch

from .anchored_direction import AnchoredDirection, paired
from .coordinated_direction import CONSISTENCY, paired_directions
from .execution_chunks import profile_chunks
from .independent_direction import LOCAL
from .paired_receiver import SIGMA
from .sibling_geometry import BLOCK


METRICS = ('point', 'within_group', 'increment', 'direction_overlap', 'receiver_repeat',
           'cross_group', 'anchor_overlap', 'consistency_loss', 'weight', 'local_main_grad',
           'consistency_grad', 'relative_grad', 'cosine', 'shared_grad', 'grad_norm')
ANCHORED_METRICS = METRICS[:7]+('scale_squared', 'scale_rmse', 'tx_direction_rms')+METRICS[7:]


class PackedSamples:
    """只为实际发送行存储 64 份响应。补齐行读取同一份零响应，保持原块的分组。"""

    def __init__(self, state, batch, device, *, foundation=False, reserve=1536*2**20):
        self.batch = batch
        self.response_chunk = None
        self.label = 'response'
        self.code, self.live = (state[k].to(device) for k in ('code', 'live'))
        f = state['factors']
        self.scale = state['scale']
        n, b, d = self.code.shape
        if foundation:
            if (d != 16 or state['prefix'].shape != (n, b//LOCAL, 64) or state['prefix'].count_nonzero()
                    or 'wire_mean' in state or 'wire' in state):
                raise ValueError('基础段不能有前档信息')
            self.mean = self.code.new_empty(n, b//LOCAL, 0)
        else:
            self.mean = state['wire_mean'].to(device)
        if (n < batch or b != BLOCK or (not foundation and d not in (32, 48)) or self.live.shape != (n, b)
                or f.shape != (n, b, 64, d) or f.dtype != torch.float16 or (not foundation and 'prefix' in state)
                or self.mean.shape != (n, b//LOCAL, {16: 0, 32: 16, 48: 48}[d])
                or not torch.isfinite(self.mean).all() or not 0 < self.scale < float('inf')):
            raise ValueError('新增段缓存的前档、布局或响应维度无效')
        if 'wire' in state:
            self.mean = state['wire'].to(device)
            if self.mean.shape != (n, b, 16 if d == 32 else 48) or not torch.isfinite(self.mean).all():
                raise ValueError('前档逐点波形异常')
        live = state['live']
        total = int(live.sum())
        size = (total+1)*64*d*f.element_size()
        target = self.code.device
        if self.code.is_cuda:
            free = torch.cuda.mem_get_info(target)[0]
            # 保留一批反向图和逐块展开的 float32 探针工作区，超出显存的场景留在主机。
            if free < size + reserve:
                target = torch.device('cpu')
        self.rows = (live.flatten().cumsum(0).view_as(live)*live).to(target)
        self.factors = torch.empty(total+1, 64, d, dtype=f.dtype, device=target)
        self.factors[0].zero_()
        cursor = 1
        for data, mask in zip(f.split(64), live.split(64), strict=True):
            batch_f = data[mask]
            self.factors[cursor:cursor+len(batch_f)].copy_(batch_f)
            cursor += len(batch_f)

    def draw(self, cpu_rng, *, indices=False):
        ids = torch.randperm(len(self.code), generator=cpu_rng)[:self.batch]
        here = ids.to(self.code.device)
        x, live, cue = (a.index_select(0, here) for a in (self.code, self.live, self.mean))
        rows = self.rows.index_select(0, here if self.factors.is_cuda else ids)
        if indices:
            return x, live, cue, rows, here
        return x, live, cue, rows

    @torch.no_grad()
    def response(self, rows, error, variance, chunk=None):
        """用首个实际批次测量同一组响应，不重复抽样、加噪或更新权重。"""
        if chunk is not None:
            return self._response(rows, error, variance, chunk)
        if self.response_chunk is None:
            self.response_chunk = profile_chunks(
                error.device, self.label, lambda n: self._response(rows, error, variance, n),
                first=max(1, len(error)//8), total=len(error), full_batch=True)
        while True:
            try:
                return self._response(rows, error, variance, self.response_chunk)
            except torch.cuda.OutOfMemoryError:
                if self.response_chunk <= 1:
                    raise
                self.response_chunk //= 2
                print(self.label, 'OOM, retry same batch with', self.response_chunk, 'blocks', flush=True)
            torch.cuda.empty_cache()

    def _response(self, rows, error, variance, chunk):
        """对每组的 ||Σ Jᵢ eᵢ||² 计算值和 2 Jᵢᵀ Σ Jⱼ eⱼ，分片不改变批量和监督。"""
        gradient = torch.empty_like(error)
        parts = []
        width = error.size(-1)
        denom = len(error)*variance
        for idx, e, out in zip(rows.split(chunk), error.split(chunk), gradient.split(chunk), strict=True):
            j = self.factors.index_select(0, idx.flatten()).to(device=e.device, dtype=e.dtype)
            j.mul_(self.scale)
            projected = torch.bmm(j, e.reshape(-1, width, 1)).reshape(-1, LOCAL, j.size(1))
            group = projected.sum(1)
            parts.append(torch.stack((projected.square().sum(), group.square().sum())))
            v = group[:, None].expand_as(projected).reshape(len(j), -1, 1)
            out.copy_(torch.bmm(j.mT, v).view_as(e))
            del j, projected, v, group
        point, cost = torch.stack(parts).sum(0)/denom
        return torch.stack((point, cost-point, cost)), gradient.mul_(2/denom)


def norm(grads):
    return torch.stack([x.square().sum() for x in grads]).sum().sqrt()


def step_gradients(model, source, cpu_rng, noise_rng):
    x, live, mean, rows = source.draw(cpu_rng)
    eps = torch.randn(x.shape, device=x.device, generator=noise_rng)*SIGMA
    link = paired if isinstance(model, AnchoredDirection) else paired_directions
    residual, penalty, direction = link(model, x, live, mean, eps, SIGMA**2, noise_rng)
    parts, derivative = source.response(rows, residual, SIGMA**2)
    norms = calibrated_gradients(model, residual, derivative, penalty)
    return torch.cat((parts, direction, norms))


def calibrated_gradients(model, residual, derivative, penalty):
    """同一口径接受探针或整幅渲染给出的码字误差梯度，逐次校准收发一致性。"""
    local = list(model.local.parameters())
    if isinstance(model, AnchoredDirection):
        main = torch.autograd.grad(residual, local, derivative, retain_graph=True)
        shared = residual.new_zeros(())
    else:
        shared, *main = torch.autograd.grad(residual, [model.rotation, *local], derivative, retain_graph=True)
        model.rotation.grad = shared.contiguous()
    extra = torch.autograd.grad(penalty, local)
    # 只比较同时接收两项监督的局部方向网络。公共正交基改变不会影响投影重合度。
    g, h = norm(main), norm(extra)
    weight = torch.where(h > 1.e-12, CONSISTENCY*g/h.clamp_min(1.e-12), 0.)
    # solve_ex 的梯度可能为列主序。手工写入 .grad 时需按参数布局交给融合 AdamW。
    for p, a, b in zip(local, main, extra, strict=True):
        p.grad = (a+weight*b).contiguous()
    cosine = sum((a*b).sum() for a, b in zip(main, extra, strict=True))/(g*h).clamp_min(1.e-20)
    norms = torch.stack((penalty.detach(), weight, g, h, weight*h/g.clamp_min(1.e-12), cosine,
                         shared.norm(), norm([p.grad for p in model.parameters()])))
    return norms
