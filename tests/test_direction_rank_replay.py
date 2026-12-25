import pytest
import torch

from gaussian_jscc.direction_rank_replay import (
    MAX_RATIO, PERCENT, divide, ranked_receive, ranked_send, replay)
from gaussian_jscc.directional_power import energy, project
from gaussian_jscc.known_direction_replay import invert
from gaussian_jscc.paired_receiver import SIGMA, protect


def test_same_total_donor_and_four_dimensional_energy_even_at_caps():
    # 依次覆盖零向量、空首组、空次组、首组触顶、保护区触顶、供能区触底和正常分配。
    z = torch.zeros(7, 16, dtype=torch.float64)
    z[:, [0, 3, 5]] = torch.tensor([[0, 0, 0], [0, .3, .7], [.25, 0, .75],
                                    [.001, .049, .95], [.01, .01, .98], [.3, .6, .1],
                                    [.1, .1, .8]], dtype=z.dtype).sqrt()
    u = torch.eye(16, dtype=z.dtype)[:, :4].expand(len(z), -1, -1)
    old, _ = protect(z, u, PERCENT)
    sent, (hi, mid, lo), first, moved = ranked_send(z, u)
    torch.testing.assert_close(energy(sent), energy(z))
    torch.testing.assert_close(sent[:, 4:], old.sent[:, 4:])
    torch.testing.assert_close(energy(sent[:, :4]), energy(old.sent[:, :4]))
    torch.testing.assert_close(ranked_receive(sent, u), z)
    assert float(hi[3]) == pytest.approx(MAX_RATIO**(-.5))
    assert float(mid[4]) == pytest.approx(MAX_RATIO**(-.5))
    assert float(lo[5]) == pytest.approx(.75**(-.5))
    assert float(first[-1]/moved[-1]) == pytest.approx(2/3)
    assert (first <= moved+1.e-12).all()


def test_rank_inverse_recovers_single_observation_and_radial_arm_is_isolated():
    rng = torch.Generator().manual_seed(151)
    z = torch.randn(163, 16, generator=rng)
    u = torch.linalg.qr(torch.randn(163, 16, 4, generator=rng, dtype=torch.float64)).Q.float()
    noise = torch.randn(4, *z.shape, generator=rng)*SIGMA
    result, audit = replay(z, u, noise, chunk=23)
    assert audit['new_top2_fraction'] > audit['old_top2_fraction']
    wave, _ = protect(z, u, PERCENT)
    torch.testing.assert_close(result['equal'], invert(wave.sent+noise, u, PERCENT)[0])
    torch.testing.assert_close(result['equal_ideal'], z+wave.undo_noise(noise, u))
    axis = torch.nn.functional.normalize(project(z, u), dim=-1)
    change = result['equal_radial_oracle']-result['equal']
    torch.testing.assert_close(change, (change*axis).sum(-1, keepdim=True)*axis)
    residual = ((result['equal_radial_oracle']-result['equal_ideal'])*axis).sum(-1)
    torch.testing.assert_close(residual, torch.zeros_like(residual), rtol=0., atol=1.e-6)
    sent, (hi, mid, lo), *_ = ranked_send(z, u)
    for i, observed in enumerate(sent+noise):
        x = ranked_receive(observed, -u[..., [1, 0, 3, 2]])
        torch.testing.assert_close(result['ranked'][i], x)
        torch.testing.assert_close(ranked_send(x, u)[0], observed, atol=2.e-6, rtol=2.e-6)
        a, b, d = divide(observed.double(), u.double())
        torch.testing.assert_close(result['ranked_ideal'][i], (hi*a+mid*b+lo*d).float(),
                                   atol=2.e-6, rtol=2.e-6)
