import gc
import math
import importlib.util
import weakref
from types import SimpleNamespace
from unittest import skipUnless

import torch

from gaussian_jscc.stable_raster import render_windows, stable_rasterization, window_splits


def test_render_releases_scene_input_before_the_next_view():
    enabled = gc.isenabled()
    gc.disable()
    try:
        field = torch.ones(3, 17, 17)
        reference = weakref.ref(field)
        image = render_windows(lambda window, raw: raw + 1, (field,), 17, 17)
        del field
        assert reference() is None
        assert image[0, 0, 0] == 2
    finally:
        if enabled:
            gc.enable()


def test_window_retry_preserves_image_and_autograd_at_odd_edges():
    field = torch.randn(3, 67, 85, requires_grad=True)
    weights = torch.randn_like(field)

    def draw(window, raw):
        x0, y0, x1, y1 = window
        if (x1-x0)*(y1-y0) > 4:
            raise RuntimeError('GS_TILE_BUDGET')
        return raw.sin()

    image = render_windows(draw, (field,), 67, 85)
    torch.testing.assert_close(image, field.sin())
    grad, = torch.autograd.grad(image, field, weights)
    torch.testing.assert_close(grad, weights*field.detach().cos())


native_available = torch.cuda.is_available() and importlib.util.find_spec('stable_gaussian_rasterization') is not None


@skipUnless(native_available, 'CUDA rasterizer')
def test_native_window_replay_matches_unsplit():
    from gaussian_jscc.rendering import render
    torch.manual_seed(23)
    raw = torch.randn(768, 14, device='cuda')*.1
    raw[:, 2] += 2.
    raw[:, 4:7] = .5
    raw[:, 7] = 1.
    raw.requires_grad_()
    world = torch.eye(4, device='cuda')
    proj = world.clone()
    proj[3, 3], proj[2, 3] = 0., 1.
    c = SimpleNamespace(image_width=93, image_height=79, FoVx=math.pi/2, FoVy=math.pi/2,
                        world_view_transform=world, full_proj_transform=proj, camera_center=world[3, :3])
    def run(budget):
        with stable_rasterization(budget):
            image = render(raw, c, 0)
            grad, = torch.autograd.grad(image.square().mean(), raw)
            if budget == 220_000:
                assert window_splits.get() > 0
        return image.detach(), grad

    full, grad = run(1 << 30)
    # The full list alone needs > 250 KiB; single tiles fit.
    tiled, tiled_grad = run(220_000)
    torch.testing.assert_close(tiled, full, rtol=0, atol=0)
    torch.testing.assert_close(tiled_grad, grad, rtol=2e-3, atol=2e-7)


@skipUnless(native_available, 'CUDA rasterizer')
def test_grazing_ellipse_rotation_against_double_precision_pixel():
    from gaussian_jscc.rendering import render
    from gaussian_jscc.local_response import rotation_matrix
    world = torch.eye(4, device='cuda')
    proj = world.clone()
    proj[3, 3], proj[2, 3] = 0., 1.
    camera = SimpleNamespace(image_width=81, image_height=81, FoVx=math.pi/2, FoVy=math.pi/2,
                             world_view_transform=world, full_proj_transform=proj, camera_center=world[3, :3])
    raw = torch.zeros(1, 14, device='cuda')
    raw[0, 2] = 2.
    raw[0, 4:7] = torch.tensor([18., .005, .005]).log()
    angle = math.atan2(.6, .8)
    raw[0, 7], raw[0, 10] = math.cos(angle/2), math.sin(angle/2)
    raw.requires_grad_()
    with stable_rasterization():
        pixel = render(raw, camera, 0)[0, 56, 60]
        native, = torch.autograd.grad(pixel, raw)
    r = raw.detach().double().requires_grad_()
    factor = (40.5 / r[0, 2]) * rotation_matrix(r[:, 7:11])[0, :2] * r[0, 4:7].exp()
    cov = factor @ factor.T + .3*torch.eye(2, device=r.device, dtype=r.dtype)
    offset = r.new_tensor([20., 16.])
    # Degree-zero color is 0.5 and opacity is sigmoid(0). This pixel is inside the support.
    expected = .25 * (-.5 * offset @ torch.linalg.solve(cov, offset)).exp()
    reference, = torch.autograd.grad(expected, r)
    torch.testing.assert_close(pixel.double(), expected, rtol=.02, atol=.002)
    torch.testing.assert_close(native[:, 10].double(), reference[:, 10], rtol=.03, atol=.02)
