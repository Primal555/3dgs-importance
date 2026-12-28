import pytest
import torch

from gaussian_jscc.coordinated_direction import CoordinatedDirection
from gaussian_jscc.power_cross import (
    ENDPOINTS, SharedLink, centered_gram, comparison_steps, moments, move_q1, q1_gradient, shared_maps, vector)
from gaussian_jscc.progressive_power import ENDS, network, transform


def test_block_response_and_full_second_moment():
    torch.manual_seed(55)
    x = torch.randn(22, 16, dtype=torch.float64)+.5
    j = torch.randn(22, 4, 16, dtype=torch.float64)
    ids = torch.tensor([0]*3+[2]*19)
    c, s = moments(x, j, ids, 3)
    target = sum((v.T @ v)*j[ids == k].square().sum()/v.square().sum()
                 for k in (0, 2) for v in [x[ids == k]])
    torch.testing.assert_close(c, target)
    torch.testing.assert_close(s, j.flatten(0, 1).T @ j.flatten(0, 1))
    maps = shared_maps(c, s)
    m = maps['free'] @ maps['free']
    r = m @ c @ m
    torch.testing.assert_close(r/r.trace(), s/s.trace())
    assert torch.linalg.cond(maps['cap145']) <= 1.4500001


@pytest.mark.parametrize('width', (16, 32, 48))
def test_preserve_energy_and_recover_with_only_observation(width):
    torch.manual_seed(width)
    matrix = torch.diag(torch.linspace(.45, 2., width))
    link = SharedLink(matrix)
    mask = torch.arange(256)[None] < torch.tensor([1, 23, 256])[:, None]
    x = torch.randn(3, 256, width)*mask[..., None]
    sent, factor = link.send(x, mask)
    torch.testing.assert_close(link.energy(x, mask), link.energy(sent, mask), rtol=3.e-6, atol=1.e-9)
    restored, estimate, fallback = link.receive(sent, mask, 0.)
    assert not fallback.any()
    torch.testing.assert_close(factor, estimate)
    torch.testing.assert_close(x, restored)
    zero, scale, bad = link.receive(torch.zeros_like(x), mask, .1)
    assert bad.all() and not zero.any() and (scale == 1).all()


def test_group_centering_and_virtual_steps():
    live = torch.arange(256)[None] < torch.tensor([33, 1])[:, None]
    g = torch.randn(int(live.sum()), 2, 16)
    gram = centered_gram(g, live)
    first = (g[:16]-g[:16].mean(0)).flatten(0, 1)
    torch.testing.assert_close(gram[0, 0], first.T @ first)
    assert not gram[0, 2:].any() and not gram[1].any()
    x = torch.randn(25)
    grads = dict(zip(ENDPOINTS, [x, x*.1, -x, torch.randn_like(x)]))
    updates, cos = comparison_steps(grads, x)
    assert cos[0][1] > .99999 and cos[1][2] < -.99999
    for v in updates.values():
        torch.testing.assert_close(v.norm(), .001*x.norm())


@pytest.mark.parametrize('level', [1, 2, 3])
def test_gradient_matches_same_progressive_wire_with_holes(level):
    torch.manual_seed(217)
    bank = [network(1)]+[CoordinatedDirection(i).requires_grad_(False) for i in range(2, level+1)]
    # 以双精度做中心差分，避开倍率头初始化时所有组并列最大值的不可微点。
    for model in bank:
        model.double()
    torch.nn.init.normal_(bank[0].gain.weight, std=.03)
    counts = [11, 19, 2]
    q = torch.randint(1, level+1, (sum(counts),))
    q[:11] = 1
    q[-1] = level
    mask = torch.arange(ENDS[level])[None] < torch.tensor(ENDS)[q, None]
    z = torch.randn(mask.shape, dtype=torch.float64)*mask
    eps = torch.randn_like(z)*mask*.25
    upstream = torch.randn_like(z)
    g, tx, rx = q1_gradient(bank, z, q, counts, eps, .0625, upstream)
    torch.testing.assert_close(tx, transform(z, q, counts, bank, None, 1))
    torch.testing.assert_close(rx, transform(tx+eps, q, counts, bank, .0625, 1))
    assert g.norm() > 0 and not any(p.grad is not None for p in bank[0].parameters())
    origin = vector(bank[0])
    offset = .000001*g/g.norm()

    def loss(delta):
        move_q1(bank[0], origin, delta)
        sent = transform(z, q, counts, bank, None, 2)
        return (transform(sent+eps, q, counts, bank, .0625, 2).double()*upstream).sum()

    torch.testing.assert_close((loss(offset)-loss(-offset))*.5, g.double() @ offset.double(),
                               rtol=2.e-5, atol=1.e-10)
