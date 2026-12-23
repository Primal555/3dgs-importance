from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import codeword_sensitivity as cs
from gaussian_jscc.data import to_raw
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec
from test_spatial_content import activate, content
from test_wire_prefix_repair import forward, pair


def test_spectrum_fits_per_point_and_freezes_directions_for_validation():
    # 两个点的高敏感方向互不重合。第三个点没有可见影响。
    gram = torch.zeros(3, 16, 16)
    gram[0, :4, :4] = torch.eye(4)*3
    gram[1, 4:8, 4:8] = torch.eye(4)
    frames = dict(local=cs.leading(gram, batch=2), shared=cs.leading(gram.sum(0, keepdim=True)))
    scores = cs.spectrum(gram, frames)
    assert scores['responsive'] == 2
    assert scores['local']['weighted'] == pytest.approx([.5, 1, 1])
    assert scores['shared']['weighted'] == pytest.approx([.375, .75, 1])
    assert cs.shares(gram[[1, 0, 2]], frames['local'])['weighted'][1] == 0
    with pytest.raises(ValueError):
        cs.shares(gram*0, frames['local'])


def test_projection_removes_selected_noise_and_keeps_signal():
    clean = torch.randn(103, 16)
    eps = torch.randn_like(clean)
    for frame in [cs.random_frame(103, 347), cs.random_frame(1, 39)]:
        for k in cs.RANKS:
            selected = frame[..., :k]
            remaining = cs.remove(clean, clean+eps, frame, k)-clean
            torch.testing.assert_close(cs.remove(clean, clean, frame, k), clean)
            torch.testing.assert_close((remaining[:, None] @ selected).abs().max(), torch.tensor(0.))
            torch.testing.assert_close(eps.square().sum(),
                                       (eps-remaining).square().sum()+remaining.square().sum())


def test_independent_draws_and_actual_mse_denominator():
    plan = dict(pilot_views=['train'], views=['val'], pilot_draws=[0, 8192, 16384, 24576],
                attribute_draws=[1, 2, 3, 4])
    assert len(cs.protocol(plan, '')['pilot_draws']) == 8
    with pytest.raises(ValueError):
        cs.protocol(dict(plan, attribute_draws=[4*8192]), '')
    with pytest.raises(ValueError):
        cs.protocol(dict(plan, views=['train']), '')
    result = cs.scores(dict(natural=[[[3., 1.], [7., 1.]]], zero=[[[1., 2.]]],
                            local_2=[[[2., .9], [4., .8]]]))
    assert result['noise_mse_reduction']['local_2'] == [.5, None]


@torch.no_grad()
def test_probes_match_full_split_receiver_gradient(content, monkeypatch):
    base, geom, f, q = content
    attr = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split')).eval()
    activate(attr)
    attr.set_scene_geometry(geom)
    attr.requires_grad_(False)
    q = q.clamp_max(1)
    live = q > 0
    xyz = delivered_positions(f[..., :3], q, attr.cfg)
    packet = forward(attr, f, q)[2]
    signal, scales = packet['received'][..., :16], packet['scales'][:, :1]

    def decode(z):
        y = attr.receive(z, scales, q, xyz, 10., noise_variance=.05)[0]
        return to_raw(attr.semantic.decode(y, live, xyz)[live], geom, attr)

    # 单像素符号探针的外积应与整条链路的精确渲染导数外积相同。
    def render(points, *args):
        return points[0, 11:12]+points[1, 12:13]*2

    scene = SimpleNamespace(degree=3, record=dict(white_background=False))
    monkeypatch.setattr(cs, 'render', render)
    probes = cs.pixel_probes(decode(signal), [None], scene, 5, torch.Generator().manual_seed(8))
    g = cs.pullback(attr, signal, scales, q, xyz, live, SimpleNamespace(power=.1), geom, probes)
    with torch.enable_grad():
        z = signal.detach().requires_grad_()
        truth, = torch.autograd.grad(render(decode(z)).sum(), z)
    t = truth[live].unsqueeze(1)
    assert t.norm() > 0
    torch.testing.assert_close(g.transpose(1, 2) @ g/5, t.transpose(1, 2) @ t)
    assert all(v.grad is None for v in attr.parameters())
