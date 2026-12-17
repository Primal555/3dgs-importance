import pytest
import torch

from gaussian_jscc.relative_channel import RelativeChannel
from gaussian_jscc.relative_timing import diagnostics, snapshot


def test_global_clipping_preserves_frequency_share_and_measures_actual_update():
    net = RelativeChannel()
    before = snapshot(net)
    for level in net.levels:
        level.basis.weight.grad = torch.zeros_like(level.basis.weight)
    net.levels[0].basis.weight.grad[0, 0] = 4.
    p = net.levels[0].phase[-1].bias
    p.grad = torch.full_like(p, 3.)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
    with torch.no_grad():
        p.add_(.25)
    result = diagnostics(net, before)
    assert result['frequency_fraction'] == pytest.approx(.64)
    assert result['frequency_by_level'] == pytest.approx([.64, 0., 0., 0., 0.])
    assert result['relative_update'] == pytest.approx(float(.25/before.norm()))
    assert result['post_norm'] == pytest.approx(1.)
    assert p.grad.item() == pytest.approx(.6)
