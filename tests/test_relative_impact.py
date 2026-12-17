"""用真实收发器核验八层合成、分项替换和交付账本。"""
from dataclasses import replace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_center import CenterTail, tables
from gaussian_jscc.data import Geometry
from gaussian_jscc.displacement_evaluation import split_relative_errors
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.relative_impact import positions, summary
from gaussian_jscc.vector_displacement import VectorDisplacement


@pytest.fixture
def tree_case():
    torch.set_num_threads(2)
    with torch.random.fork_rng():
        torch.manual_seed(714)
        model = OnlineGeometry().eval()
        model.vector = VectorDisplacement(model)
        model.fine.dense_grid = True
        counts = np.array([256, 216, 157, 131, 17, 3])
        points = np.random.default_rng(201).integers(0, 65536, size=(counts.sum(), 3))/65535.
        args = (points, counts, Geometry([-1.]*3, [4., 12., 7.], 16), torch.ones(len(counts), 3), 10., 703)
        with torch.no_grad():
            original = model(*args)
            model.center_tail = CenterTail()
            model.center_lookup = tables(model.fine)
        yield model.requires_grad_(False), args, original


def test_center_and_relative_reconstruction(tree_case):
    m, a, orig = tree_case
    rx, t = m(*a, return_tree=True)
    assert rx.fields == orig.fields
    assert torch.equal(rx.unit, t.origin+t.project(t.recovered))
    assert torch.equal(rx.unit, m(*a).unit)
    swaps = dict(positions(t))
    assert len(swaps) == 8
    exact = t.origin+t.project(t.target)
    ref = split_relative_errors(rx.unit, exact, a[1])['correct_4_8']
    torch.testing.assert_close(swaps['both'], ref, atol=1e-6, rtol=0)
    changes = sum(swaps[f'level_{level}']-rx.unit for level in range(4, 9))
    torch.testing.assert_close(changes, swaps['both']-rx.unit, atol=2e-6, rtol=0)
    no_scale = dict(positions(replace(t, log_ratio=torch.zeros_like(t.log_ratio))))
    assert torch.equal(no_scale['range'], rx.unit)
    assert torch.equal(no_scale['normalized'], swaps['both'])
    no_unit = dict(positions(replace(t, recovered=t.target*t.log_ratio.exp2())))
    torch.testing.assert_close(no_unit['range'], no_unit['both'], rtol=0, atol=5e-7)


def test_paired_mean():
    rows = [dict(draw=i, uses=8, scores=dict(received=dict(source_psnr=8., photo_psnr=6.),
                                              both=dict(source_psnr=8.+i, photo_psnr=6.-i))) for i in range(3)]
    assert summary(rows)['delta']['both'] == dict(source_psnr=1., photo_psnr=-1.)
    with pytest.raises(ValueError):
        summary(rows*2)
