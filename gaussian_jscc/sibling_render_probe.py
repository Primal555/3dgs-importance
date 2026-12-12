"""Paired CPU rendering for the first AWGN realization of a sibling-geometry audit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from .data import Geometry, to_raw
from .pixel_local_renderer import _cpu_project, _members, _ranges, _sort_entries
from .sibling_geometry import BLOCK


def blend_cpu(projected, ranges, entries, height, width, white):
    """Batch contributors in the existing CPU tile compositing rule, preserving depth and termination."""
    image = np.zeros((((height+15)//16)*16, ((width+15)//16)*16, 3), dtype=np.float32)
    yy, xx = np.indices((16, 16), dtype=np.float32).reshape(2, 256)
    for tile, (first, end) in enumerate(ranges):
        ty, tx = divmod(tile, (width+15)//16)
        x, y = xx+16*tx, yy+16*ty
        trans = np.ones(256, np.float32)
        rgb = np.zeros((256, 3), np.float32)
        active = np.flatnonzero((x < width) & (y < height))
        for start in range(first, end, 128):
            if not len(active):
                break
            p = projected[entries[start:min(start+128, end)]]
            dx = p[:, 0, None] - x[active]
            dy = p[:, 1, None] - y[active]
            power = -.5*(p[:, 3, None]*dx**2+p[:, 5, None]*dy**2)-p[:, 4, None]*dx*dy
            alpha = np.minimum(.99, p[:, 6, None]*np.exp(np.minimum(power, 0)))
            alpha[(power > 0) | (alpha < 1./255)] = 0
            alpha *= p[:, 7, None]
            before = np.empty_like(alpha)
            before[0] = trans[active]
            # Start the product from the carried transmittance, as in the rasterizer.
            factors = 1-alpha
            factors[0] *= before[0]
            after = np.cumprod(factors, axis=0)
            before[1:] = after[:-1]
            accepted = after >= .0001
            weights = (alpha * before) * accepted
            rgb[active] += weights.T @ p[:, 8:11]
            last = accepted.sum(axis=0) - 1
            moved = last >= 0
            trans[active[moved]] = after[last[moved], np.flatnonzero(moved)]
            active = active[accepted[-1]]
        if white:
            rgb += trans[:, None]
        image[16*ty:16*ty+16, 16*tx:16*tx+16] = rgb.reshape(16, 16, 3)
    return image[:height, :width]


@torch.inference_mode()
def render_cpu(raw, camera, degree, white):
    # Projection, covariance, SH, tile membership and depth ordering are the repo's reference implementation.
    p = _cpu_project(raw, torch.ones(len(raw)), camera, degree)
    h, w = camera.image_height, camera.image_width
    tiles, ids = _members(p, h, w)
    order = _sort_entries(tiles, ids, p[ids, 2])
    ranges = _ranges(tiles[order], ((h+15)//16)*((w+15)//16))
    return blend_cpu(p.numpy(), ranges.numpy(), ids[order].numpy(), h, w, white)


@torch.inference_mode()
def decode_gaussians(received, model, variance):
    """Decode all packet rows in their received block; keep all attributes paired with their received XYZ."""
    geom = Geometry(received.bounds[:3], received.bounds[3:], 16)
    model.set_scene_geometry(geom)
    counts = received.counts
    offsets = np.r_[0, np.cumsum(counts)]
    output = torch.empty((len(received.tiers), 3+len(model.attr_mean)))
    device = next(model.parameters()).device
    for ib in range(0, len(counts), 16):
        nb = min(16, len(counts)-ib)
        lengths = counts[ib:ib+nb]
        live = torch.from_numpy(np.arange(BLOCK)[None, :] < lengths[:, None])
        rows = slice(offsets[ib], offsets[ib+nb])
        if rows.start == rows.stop:
            continue
        q = torch.zeros((nb, BLOCK), dtype=torch.long)
        q[live] = torch.from_numpy(received.tiers[rows].astype(np.int64))
        layer = int(q.max())
        width = (0, 8, 24, 48)[layer]
        z = torch.zeros((nb, BLOCK, 2*width))
        z[live] = torch.from_numpy(received.attributes[rows, :width].copy().view(np.float32))
        xyz = torch.zeros((nb, BLOCK, 3))
        xyz[live] = torch.from_numpy(received.unit[rows].astype(np.float32))
        gains = torch.from_numpy(received.gains[ib:ib+nb, :layer])
        xyz, live = xyz.to(device), live.to(device)
        y, _ = model.receive(z.to(device), gains.to(device), q.to(device), xyz, 10., noise_variance=variance)
        f = model.semantic.decode(y, live, xyz)
        output[rows] = to_raw(f[live], geom, model).cpu()
    return output


def _mse(a, b):
    return float(np.mean(np.square(a-b), dtype=np.float64))


def _psnr(mse):
    return float(-10*np.log10(max(mse, 1e-12)))


def _pixels(image):
    return np.rint(np.clip(image, 0, 1)*255).astype(np.uint8)


class PairedRender:
    def __init__(self, raw, views, degree, white, n, archived_images):
        if not 1 <= n <= len(views):
            raise ValueError('invalid number of render views')
        self.degree, self.white = degree, white
        names = list(views)
        def target(i):
            name = names[i]
            camera = views[name]
            source = render_cpu(raw, camera, degree, white)
            with Image.open(camera.photo_path) as img:
                rgb = img.convert('RGB').resize((camera.image_width, camera.image_height))
                photo = np.asarray(rgb, dtype=np.float32)/255.
            item = (name, camera, source, photo)
            if archived_images is None:
                return item, None
            src = Path(archived_images)/f'{i:03d}_source.png'
            pic = Path(archived_images)/f'{i:03d}_photo.png'
            if src.is_file() and pic.is_file():
                with Image.open(src) as img:
                    saved = np.asarray(img.convert('RGB'), dtype=np.float32)/255.
                with Image.open(pic) as img:
                    saved_photo = np.asarray(img.convert('RGB'))
                error = _mse(_pixels(source).astype(np.float32)/255., saved)
                same_photo = np.array_equal(saved_photo, _pixels(photo))
                if not same_photo or _psnr(error) < 55.:
                    raise ValueError(f'CPU rendering reference mismatch in {name}: source {_psnr(error):.2f}, photo {same_photo}')
                return item, dict(view=name, source_png_psnr=_psnr(error), photo_exact=same_photo)
            return item, None
        indices = np.arange(n) * len(views) // n
        with threadpool_limits(limits=1, user_api='blas'), ThreadPoolExecutor(max_workers=min(2, n)) as pool:
            samples = list(pool.map(target, indices))
        self.targets = [value for value, _ in samples]
        self.anchor_checks = [check for _, check in samples if check is not None]
        if archived_images is not None and not self.anchor_checks:
            raise ValueError('requested camera sample contains no archived reference images')
        self.source_photo_psnr = float(np.mean([_psnr(_mse(source, photo)) for _, _, source, photo in self.targets]))

    def measure(self, received, model, variance):
        raw = decode_gaussians(received, model, variance)
        return self.measure_raw(raw)

    def measure_raw(self, raw):
        """Score a decoded scene against the same cameras and uncompressed targets."""
        def measure_view(item):
            name, camera, source, photo = item
            img = render_cpu(raw, camera, self.degree, self.white)
            return dict(view=name, source_psnr=_psnr(_mse(img, source)), photo_psnr=_psnr(_mse(img, photo)))
        with threadpool_limits(limits=1, user_api='blas'), ThreadPoolExecutor(max_workers=min(2, len(self.targets))) as pool:
            rows = list(pool.map(measure_view, self.targets))
        return dict(views=rows, **{key: float(np.mean([row[key] for row in rows]))
                                   for key in ('source_psnr', 'photo_psnr')})
