import pytest
import torch

from gaussian_jscc.codeword_axis_probe import axes, compare, exchange, matched, unit


@pytest.mark.parametrize('width', [16, 48])
def test_control_preserves_point_and_prefix_energy_and_rank(width):
    rng = torch.Generator().manual_seed(7)
    d = torch.randn(4, 6, width, generator=rng)
    d[0, 3] = 0.
    directions = axes(d, 16)
    assert len(directions) == (1 if width == 16 else 3)
    for u in directions.values():
        torch.testing.assert_close(u.flatten(1).norm(dim=1), torch.ones(4))
        v = matched(u, rng)
        assert not torch.allclose(u, v)
        for sl in (slice(16), slice(16, None)):
            torch.testing.assert_close(u[..., sl].norm(dim=-1), v[..., sl].norm(dim=-1))
    with pytest.raises(ValueError):
        unit(d*0)


def test_swapped_noise_is_iid_with_same_marginal_variance():
    rng = torch.Generator().manual_seed(43)
    a, b = torch.randn(2, 20000, 2, 3, generator=rng)*(.05**.5)
    u = unit(torch.randn(1, 2, 3, generator=rng))
    l, r = exchange(a, b, u)
    torch.testing.assert_close((l*u).sum((1, 2)), (b*u).sum((1, 2)))
    torch.testing.assert_close(torch.stack(exchange(l, r, u)), torch.stack((a, b)))
    torch.testing.assert_close(torch.cov(torch.cat([l, r], 1).flatten(1).T), .05*torch.eye(12),
                               rtol=0., atol=.002)


def test_linear_orthogonal_render_effects_and_sparse_projection():
    a = torch.zeros(3)
    b = torch.tensor([2., 4., -1.])
    c = torch.tensor([0., 4., 0.])
    values = compare([a, b, c, b-c], torch.tensor([1]), torch.ones(1))
    torch.testing.assert_close(values, torch.tensor([[10.5, 8.], [8., 8.], [2.5, 0.]]))
