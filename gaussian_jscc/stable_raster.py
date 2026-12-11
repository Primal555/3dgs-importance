"""Bound the tile sort workspace without changing cameras, splats, or compositing order."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.utils.checkpoint import checkpoint


bin_budget = ContextVar('gaussian_bin_budget_bytes', default=None)
window_splits = ContextVar('gaussian_raster_window_splits', default=0)


@contextmanager
def stable_rasterization(budget_bytes=1 << 30):
    if budget_bytes <= 0:
        raise ValueError('the tile binning budget must be positive')
    # Check the separate extension before loading scenes or allocating training caches.
    from stable_gaussian_rasterization import GaussianRasterizer
    token = bin_budget.set(budget_bytes)
    counter = window_splits.set(0)
    try:
        yield
    finally:
        window_splits.reset(counter)
        bin_budget.reset(token)


def render_windows(draw, inputs, height, width):
    """On overflow, assemble disjoint 16x16 tile windows into the original full image.

    The native renderer rejects the allocation before reserving the bin buffer.
    Each accepted window retains the original viewport, depth ordering and alpha test.
    Replay saves only raw inputs per window so backward also fits the same budget.
    """
    grid = (0, 0, (width + 15)//16, (height + 15)//16)

    def visit(window, replay):
        x0, y0, x1, y1 = window

        def crop(*tensors):
            image = draw(window, *tensors)
            if window == grid:
                return image
            return image[:, 16*y0:16*y1, 16*x0:16*x1].clone()

        try:
            if replay and torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
                return checkpoint(crop, *inputs, use_reentrant=False, preserve_rng_state=False)
            return crop(*inputs)
        except RuntimeError as exc:
            if 'GS_TILE_BUDGET' not in str(exc):
                raise
            if x1-x0 == 1 and y1-y0 == 1:
                raise RuntimeError(f'one raster tile exceeds the bin budget at {window}') from exc
            window_splits.set(window_splits.get() + 1)
        # Leave the exception scope before allocating another native workspace.
        if x1-x0 >= y1-y0:
            mid = (x0+x1)//2
            return torch.cat((visit((x0, y0, mid, y1), True),
                              visit((mid, y0, x1, y1), True)), dim=2)
        mid = (y0+y1)//2
        return torch.cat((visit((x0, y0, x1, mid), True),
                          visit((x0, mid, x1, y1), True)), dim=1)

    try:
        return visit(grid, False)
    finally:
        # The recursive closure would keep the input scene alive until cyclic GC.
        del visit
