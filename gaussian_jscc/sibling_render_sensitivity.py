"""Estimate source-render sensitivity and score received scenes on disjoint cameras."""
import math

import numpy as np
import torch
from PIL import Image

from .rendering import render
from .sibling_render_allocation import detail_gradients
from .sibling_render_probe import decode_gaussians


def spaced(names, n):
    names = list(names)
    if not 1 <= n <= len(names):
        raise ValueError('invalid camera sample size')
    return [names[i] for i in np.arange(n) * len(names) // n]


def estimate(raw, ids, counts, span, views, degree, white, device, probes, seed):
    """Hutchinson diagonal for per-view RGB MSE in the transmitted tree basis."""
    if probes < 1 or not len(views):
        raise ValueError('render sensitivity requires training views and probes')
    xyz = raw[:, :3].to(device).contiguous().requires_grad_()
    attrs = raw[:, 3:].to(device).contiguous()
    live = torch.as_tensor(ids, device=device)
    scale = torch.as_tensor(span, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    sums = None
    for name, camera in views.items():
        image = render(torch.cat((xyz, attrs), dim=1), camera, degree, white)
        for j in range(probes):
            sign = torch.randint(2, image.shape, dtype=torch.int8, device=device, generator=generator)
            sign = sign.to(image.dtype).mul_(2).sub_(1).div_(math.sqrt(image.numel()))
            gradient, = torch.autograd.grad(image, xyz, sign, retain_graph=j+1 < probes)
            rows = (gradient[live] * scale).detach().cpu().double().numpy()
            details = detail_gradients(rows, counts)
            if sums is None:
                sums = [np.zeros_like(component) for component in details]
            for total, component in zip(sums, details):
                total += component**2
        del image, gradient
        print('source render gradient', name, flush=True)
    result = [s/(len(views)*probes) for s in sums]
    if any(not np.isfinite(s).all() or not np.any(s > 0) for s in result):
        raise ArithmeticError('empty or nonfinite render sensitivity')
    return result


def _psnr(mse):
    return -10*math.log10(max(float(mse), 1e-12))


@torch.inference_mode()
def error(image, target):
    return float((image-target).square().mean(dtype=torch.float64))


class TestRenders:
    @torch.inference_mode()
    def __init__(self, raw, views, degree, white, device):
        self.degree, self.white, self.device = degree, white, device
        self.views, self.source, self.photos = views, {}, {}
        raw_gpu = raw.to(device)
        for name, camera in views.items():
            self.source[name] = render(raw_gpu, camera, degree, white).cpu()
            with Image.open(camera.photo_path) as image:
                rgb = image.convert('RGB').resize((camera.image_width, camera.image_height))
                self.photos[name] = torch.tensor(np.asarray(rgb)).permute(2,0,1).float().div_(255)
        self.source_photo_psnr = float(np.mean([_psnr(error(self.source[n], self.photos[n])) for n in views]))

    @torch.inference_mode()
    def measure(self, received, model, variance, names):
        raw = decode_gaussians(received, model, variance).to(self.device)
        rows = []
        for name in names:
            image = render(raw, self.views[name], self.degree, self.white).cpu()
            rows.append(dict(view=name, source_psnr=_psnr(error(image, self.source[name])),
                             photo_psnr=_psnr(error(image, self.photos[name]))))
        return rows


@torch.inference_mode()
def displacement_check(raw, ids, displacement, views, degree, white, device):
    """Independent forward perturbations with source attributes; q0 rows remain present."""
    original = raw.to(device)
    moved = original.clone()
    moved[torch.as_tensor(ids, device=device), :3] += torch.as_tensor(displacement, dtype=raw.dtype, device=device)
    return {name: error(render(moved, camera, degree, white), render(original, camera, degree, white))
            for name, camera in views.items()}
