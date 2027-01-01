"""Real-CUDA forward and inactive-mask checks for local allocation training."""
import math
from types import SimpleNamespace

import torch

from .rendering import render
from .render_objective import image_distortion


@torch.enable_grad()
def check_mask_backend(device):
    """用一个可见点和它的零掩码副本验证当前设备，避免整场编码后才发现内核不兼容。"""
    raw = torch.zeros((1, 14), device=device)
    raw[0, 2] = raw[0, 7] = 1.
    raw[0, 4:7] = -2.
    eye = torch.eye(4, device=device)
    camera = SimpleNamespace(image_height=32, image_width=32, FoVx=1., FoVy=1.,
                             camera_center=raw.new_zeros(3), world_view_transform=eye,
                             full_proj_transform=eye, original_image=raw.new_zeros((3, 32, 32)))
    major, minor = torch.cuda.get_device_capability(device)
    try:
        stats = check_masked_renderer(raw, camera, 0)
        torch.cuda.synchronize(device)
    except RuntimeError as err:
        raise RuntimeError(f'掩码渲染自检失败，当前设备为 sm_{major}{minor}。'
                           '请核对 mask_diff_gaussian_rasterization 编译架构和 CUDA 环境。'
                           f'原始错误为 {err}') from err
    if (not math.isfinite(stats['ordinary_vs_masked_max_abs'])
            or not math.isfinite(stats['zero_mask_gradient_norm'])
            or stats['zero_mask_gradient_norm'] <= 0 or stats['zero_mask_nonzero_count'] != 1):
        raise RuntimeError(f'已知可见点的零掩码梯度或前向值异常，{stats}')
    return dict(architecture=f'sm_{major}{minor}', **stats)


def check_masked_renderer(raw, camera, degree, white_background=False, candidates=256,
                          max_forward_error=1e-3):
    """A hard-zero shadow must not change the deployed ordinary render."""
    if raw.device.type != 'cuda' or not len(raw):
        raise ValueError('mask renderer check needs a nonempty CUDA scene')
    try:
        import mask_diff_gaussian_rasterization  # noqa: F401
    except ImportError as error:
        raise RuntimeError('joint allocation needs the MaskGaussian CUDA rasterizer; '
                           'build/install submodules/mask-diff-gaussian-rasterization') from error
    count = min(candidates, len(raw))
    with torch.no_grad():
        deployed = render(raw, camera, degree, white_background)
    shadow = torch.cat((raw, raw[:count]), 0)
    zeros = raw.new_zeros(count, requires_grad=True)
    existence = torch.cat((raw.new_ones(len(raw)), zeros))
    masked = render(shadow, camera, degree, white_background, existence)
    difference = (masked.detach() - deployed).abs()
    image_target = camera.original_image[:3].to(raw.device)
    image_loss = image_distortion(masked, image_target)
    shadow_gradient = torch.autograd.grad(image_loss, zeros)[0]
    stats = {'ordinary_vs_masked_max_abs': float(difference.max()),
             'ordinary_vs_masked_mse': float(difference.square().mean()),
             'zero_mask_gradient_norm': float(shadow_gradient.norm()),
             'zero_mask_nonzero_count': int((shadow_gradient != 0).sum()),
             'checked_zero_mask_candidates': count,
             'note': 'Nonzero gradient count depends on whether sampled candidates are visible; synthetic CPU tests cover the derivative path.'}
    if stats['ordinary_vs_masked_max_abs'] > max_forward_error:
        raise RuntimeError('MaskGaussian renderer changes hard-forward image beyond tolerance: '
                           f'{stats}; do not train with a mismatched visual objective')
    return stats
