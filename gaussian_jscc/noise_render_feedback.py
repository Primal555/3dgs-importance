"""同一次编码的有限符号直解和两次独立受噪观测，用于分配训练图像的 RGB 权重。"""
import torch
from torch.nn import functional as F

from .attribute_neighborhood import neighborhood
from .budgeted_allocation_kernel import rng_state, set_rng
from .data import to_raw
from .position_delivery import delivered_positions


TILE = 32
STRENGTH = .5
CAP = 4.


def selected_visits(visits):
    """每个场景内按布局分别轮换，避免固定间隔只抽到一种布局。"""
    counts = [0, 0]
    chosen = set()
    for visit, (finite, mixed) in enumerate(visits, 1):
        if not finite:
            counts[mixed] += 1
            if counts[mixed] % 4 == (3 if mixed else 1):
                chosen.add(visit)
    return chosen


def protocol(visits, scenes):
    selected = selected_visits(visits)
    return dict(tile=TILE, strength=STRENGTH, relative_risk_cap=CAP, noisy_draws=2,
                clean_gradient=False, masks='same donor censorship and query skip for both AWGN draws',
                uniform_updates=scenes*sum(not visits[i-1][1] for i in selected),
                mixed_updates=scenes*sum(visits[i-1][1] for i in selected),
                scope='per tier, AWGN render only, every fourth visit within each scene and layout',
                target='source RGB, finite reference uses zero receiver variance',
                risk='positive part of tile mean paired AWGN MSE minus finite MSE',
                weight='1 + strength * clipped relative risk, normalized to unit pixel mean',
                loss='mean of both source RGB losses with detached weights, standard SSIM and auxiliaries averaged')


@torch.no_grad()
def spatial_weights(a, b, finite, target):
    """边缘小块按实际像素求均值，整幅图按像素面积归一。"""
    noisy_error = .5*((a-target).square()+(b-target).square())
    clean_error = (finite-target).square()
    delta = (noisy_error-clean_error).mean(0, keepdim=True)
    tile = F.avg_pool2d(delta, TILE, stride=TILE, ceil_mode=True, count_include_pad=False).clamp_min_(0)
    h, w = delta.shape[-2:]
    risk = tile.repeat_interleave(TILE, 1).repeat_interleave(TILE, 2)[:, :h, :w]
    scale = risk.mean()
    relative = (risk/scale.clamp_min(1.e-12)).clamp_max_(CAP)
    weight = 1 + STRENGTH*relative
    weight = weight/weight.mean()
    return weight, dict(finite_mse=clean_error.mean(), awgn_mse=noisy_error.mean(),
                        delta_mse=delta.mean(), positive_delta=scale,
                        affected_fraction=(risk > 0).float().mean(),
                        max_weight=weight.max(), weight_std=weight.std(unbiased=False))


def paired_batch(model, data, q, scene, snr, seed, objective, finite_rows):
    """主观测沿用训练随机序列。第二个观测使用独立噪声，共用接收端训练掩码。"""
    active = q > 0
    xyz = delivered_positions(data[..., :3], q, model.cfg)
    graph = neighborhood(model.neighbor, xyz, active)
    y = data[..., 59:59+model.cfg.latent_dim]
    z, scales = model.encode(y, q, snr, xyz=xyz, graph=graph)
    live = model.symbol_mask(q, z.shape[-1])
    power = z.square().masked_fill(~live, 0).sum() / (live.sum()/2).clamp_min(1)

    def noisy(observed):
        details = dict(transmitted_power=power)
        yh, _ = model.receive(observed, scales, q, xyz, snr, noise_variance=10**(-snr/10)/2,
                              wire_target=z, wire_details=details, graph=graph)
        return objective((model.semantic.decode(yh, active, xyz), yh, details))

    first = model.transmit(z, snr)
    state = rng_state(z.device)
    a, aux_a, terms_a = noisy(first)
    with torch.random.fork_rng(devices=[z.device] if z.is_cuda else []):
        second = model.transmit(z, snr, generator=torch.Generator(device=z.device).manual_seed(seed))
        set_rng(state, z.device)
        b, aux_b, terms_b = noisy(second)
    # 有限符号直解只用于权重估计。梯度回放时不再执行该分支。
    if not torch.is_grad_enabled():
        clean, _ = model.receive(z, scales, q, xyz, snr, noise_variance=0., graph=graph)
        pred = model.semantic.decode(clean, active, xyz)
        finite_rows.append(to_raw(pred[active], scene.geometry, model))
    terms = {k: .5*(v+terms_b[k]) for k, v in terms_a.items()}
    return torch.cat((a, b), -1), .5*(aux_a+aux_b), terms


class NoiseRenderTask:
    def __init__(self, task):
        self.task = task
        self.finite_rows = []
        self.metrics = {}

    def backward_scene(self, packed):
        from .rendering import render

        finite = torch.cat(self.finite_rows)
        self.finite_rows.clear()
        left, right = [x.detach().contiguous().requires_grad_() for x in packed.chunk(2, -1)]
        if finite.shape != left.shape or finite.requires_grad:
            raise ValueError('有限符号参照与带噪场景需要逐点对齐并停止梯度')
        task = self.task
        records = []
        for cam in task.cameras:
            target = task.reference.get(cam, packed.device).detach()
            with torch.no_grad():
                clean = render(finite, cam, task.degree, task.white_background)
            a, b = [render(x, cam, task.degree, task.white_background) for x in (left, right)]
            w, row = spatial_weights(a, b, clean, target)
            _, ta = task.objective(a, target)
            _, tb = task.objective(b, target)
            rgb = .5*(w*((a-target).square()+(b-target).square())).mean()
            loss = rgb + .5*(ta['image_aux_weighted']+tb['image_aux_weighted'])
            (loss/len(task.cameras)).backward()
            row.update(weighted_mse=rgb.detach(), render=loss.detach(),
                       ssim_loss=.5*(ta['image_ssim_loss']+tb['image_ssim_loss']).detach())
            records.append(row)
        packed.grad = torch.cat((left.grad, right.grad), -1)
        means = {k: torch.stack([row[k] for row in records]).mean() for k in records[0]}
        self.metrics = dict(zip(means, torch.stack(list(means.values())).tolist()))
        return means['render']
