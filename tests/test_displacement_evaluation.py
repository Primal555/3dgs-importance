from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.channel_spatial import ChannelSpatialDenoiser
from gaussian_jscc.data import Geometry
from gaussian_jscc.displacement_evaluation import (neighbor_change, presentation, real_cost,
                                                   split_effects, verify_replay)


def test_geometry_does_not_move_padding_or_use_other_blocks():
    cfg = SimpleNamespace(rates=[0, 8, 24, 48], channel_denoiser_mode='spatial',
                          channel_denoiser_neighbors=3, channel_denoiser_hidden=16, latent_dim=128)
    attr = SimpleNamespace(neighbor=ChannelSpatialDenoiser(cfg, 3))
    scene = SimpleNamespace(geom=Geometry([0.]*3, [1.]*3, 16))
    xyz = torch.tensor([[0., 0., 0.], [.1, 0., 0.], [.3, 0., 0.], [.8, 0., 0.], [.01, 0., 0.]])
    p = SimpleNamespace(tiers=torch.tensor([1, 2, 1, 3, 1]), counts=np.array([4, 1]), attribute_uses=96)
    rx = SimpleNamespace(frame=torch.tensor([0., 0., 0., 1., 1., 1.]), unit=xyz.clone(),
                         fields={'pilot': 32})
    assert neighbor_change(attr, p, rx, scene, xyz) == dict(changed_first=0, has_neighbor=4, lost=0,
                                                           edges=8, lost_q1_to_q2=0, q1_to_q2=2)
    rx.unit[1, 0] = .98
    changed = neighbor_change(attr, p, rx, scene, xyz)
    assert changed['lost_q1_to_q2'] > 0 and changed['changed_first'] > 0
    assert real_cost(p, rx) == {'pilot': 32, 'attributes': 96}
    p.attribute_uses += 1
    with pytest.raises(ValueError):
        real_cost(p, rx)


def test_only_selected_path_changes():
    a, b = torch.zeros(4, 59), torch.ones(4, 59)
    r = split_effects(a, b, lambda x: x)
    assert torch.equal(r['relative'], b)
    assert torch.equal(r['attribute_only'] + r['position_only'], b)
    assert r['attribute_only'][:, :3].sum() == 0 and r['position_only'][:, 3:].sum() == 0


def test_paired_noise_and_reference():
    scene = SimpleNamespace(name='test', blocks=42, record={'validation_view_names': list(range(64))})
    cfg = SimpleNamespace(seed=42, validation_views=8)
    a = presentation(scene, 0, cfg, 0, 5.)
    b = presentation(scene, 0, cfg, 1, 5.)
    c = presentation(scene, 0, cfg, 1, 10.)
    assert a.layout == b.layout == c.layout and a.views == b.views == c.views
    assert a.draw != b.draw == c.draw
    psnr = {'source_psnr': 25., 'photo_psnr': 22.}
    common = dict(draw=a.draw, views=list(a.views), fields={'gain': 16}, layout=a.layout)
    row = dict(**common, arms={'base':dict(full=psnr)})
    verify_replay(row, dict(**common, **psnr))
    row['draw'] = b.draw
    with pytest.raises(ValueError):
        verify_replay(row, dict(**common, **psnr))
