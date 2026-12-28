from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.block_direction import RATIO, Segment
from gaussian_jscc.coordinated_direction import CoordinatedDirection, FIXED
from gaussian_jscc.enhancement_direction_audit import ideal_cost
from gaussian_jscc.enhancement_energy import MODES, allocation, map_section
from gaussian_jscc.enhancement_energy_audit import expected
from gaussian_jscc.enhancement_energy_eval import PairedPackets
from gaussian_jscc.progressive_power import ENDS, network, section, transform


@pytest.mark.parametrize('fraction', [.05, .12])
def test_block_inverse_including_both_caps(fraction):
    p = torch.tensor([0., .001, .021, .04, .1, .34, .6, .95, .99999, 1.], dtype=torch.float64)
    m = (1-p)*torch.linspace(0, 1, len(p), dtype=p.dtype)
    low = 1-p-m
    ratio, moved = allocation(p, m, low, fraction, receiving=False)
    total = p*ratio.square()+m*RATIO**2+low
    hi = p*ratio.square()/total
    reference = torch.minimum(3*p, .25*(1-p)).clamp_max(fraction)
    torch.testing.assert_close(moved, reference)
    torch.testing.assert_close(hi-p, reference)
    inv, _ = allocation(hi, m*RATIO**2/total, low/total, fraction, receiving=True)
    torch.testing.assert_close(inv, ratio)


@pytest.mark.parametrize('stage', [2, 3])
@pytest.mark.parametrize('fraction', MODES.values())
def test_receiver_independent_and_energy(stage, fraction):
    torch.manual_seed(71)
    sender = CoordinatedDirection(stage)
    receiver = CoordinatedDirection(stage)
    with torch.no_grad():
        sender.rotation.normal_(std=.06)
        sender.local[-1].weight.normal_(std=.05)
    receiver.load_state_dict(sender.state_dict())
    live = torch.arange(256)[None] < torch.tensor([1, 2, 16, 23, 70, 256, 256])[:, None]
    x = torch.randn(*live.shape, sender.width)*live[..., None]
    x[-1].zero_()
    cue = torch.randn(len(x), 16, sender.prefix_width)
    sent, stats = map_section(sender, x, live, cue, None, fraction)
    assert stats['drift'].max() < 3.e-6
    torch.testing.assert_close(sent.square().sum((1, 2)), x.square().sum((1, 2)), rtol=3.e-6, atol=1.e-6)
    clean, _ = map_section(receiver, sent, live, cue, 0., fraction)
    torch.testing.assert_close(clean, x, atol=8.e-6, rtol=2.e-5)
    y = sent+torch.randn_like(sent)*.22
    recovered, _ = map_section(receiver, y, live, cue+.02, .05, fraction)
    assert torch.isfinite(recovered).all() and not recovered[~live].any()
    if fraction is None:
        torch.testing.assert_close(sent, sender.transfer(x, live, cue)[0])
        torch.testing.assert_close(recovered, receiver.transfer(y, live, cue+.02, .05)[0])
    else:
        assert stats['moved'][0].abs() < 1.e-6
        torch.testing.assert_close(stats['moved'][-2]/stats['energy'][-2], torch.tensor(fraction))


def test_fixed_matches_previous_crossfit_calculation():
    torch.manual_seed(72)
    m, d = [torch.randn(7, 16, 4, 32) for _ in range(2)]
    m, d = m.mT @ m, d.mT @ d
    common = torch.eye(32)[:, :8]
    axes = torch.eye(32)[:, 4:12].expand(7, 16, -1, -1)
    high, mean, low = torch.rand(3, 7)
    result = expected(m, d, common, axes, (high, mean, low), None)
    scale = ((high*FIXED**2+mean*RATIO**2+low)/(high+mean+low)).sqrt()
    old = ideal_cost(m, d, common, axes, scale).double().sum()
    torch.testing.assert_close(result[2], old, rtol=1.e-6, atol=1.e-8)


@pytest.mark.parametrize('stage', [2, 3])
@torch.no_grad()
def test_full_receiver_matches_prior_fixed_and_preserves_prefix(stage):
    torch.manual_seed(73)
    bank = [network(1), CoordinatedDirection(2), CoordinatedDirection(3)][:stage]
    counts = [11, 256, 1, 25, 129, 10, 4]
    tiers = torch.randint(1, stage+1, (sum(counts),))
    tiers[:11] = 1
    tiers[267] = stage
    mask = torch.arange(ENDS[stage])[None] < torch.tensor(ENDS)[tiers, None]
    z = torch.randn(mask.shape)*mask
    packet = SimpleNamespace(tiers=tiers, received=z, counts=counts)
    seg = Segment.from_packet(tiers, counts, stage)
    pair = PairedPackets(packet, seg, bank, 2)
    for _, x, _ in pair.recover(None, 0.):
        torch.testing.assert_close(x, z, atol=8.e-6, rtol=2.e-5)
    eps = torch.randn_like(z)*mask*.22
    sent = transform(z, tiers, counts, bank, None, 3)
    original = transform(sent+eps, tiers, counts, bank, .05, 3)
    values = {k: v.clone() for k, v, _ in pair.recover(eps, .05)}
    torch.testing.assert_close(original, values['fixed145'], atol=8.e-6, rtol=2.e-5)
    for name in MODES:
        torch.testing.assert_close(values[name][:, :section(stage).start],
                                   values['prefix'][:, :section(stage).start], atol=0., rtol=0.)
        assert not values[name][~mask].any()
        assert not torch.equal(values[name], values['prefix'])
