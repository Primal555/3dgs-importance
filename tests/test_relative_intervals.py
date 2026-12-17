import torch

from gaussian_jscc.geometry_rounds import supplement_refs
from gaussian_jscc.online_geometry_training import Visit
from gaussian_jscc.relative_channel import RelativeChannel
from gaussian_jscc.relative_experiment import link, allocated_packet, sample
from gaussian_jscc.relative_interval_experiment import pair
from gaussian_jscc.relative_intervals import IntervalReceiver, MID
from test_relative_experiment import setup
from test_relative_impact import tree_case


@torch.no_grad()
def test_prefix_mass_and_endpoints(tree_case):
    m, _, _ = tree_case
    m.relative_tail = RelativeChannel()
    receiver = IntervalReceiver(m)
    for j, grid in enumerate(receiver.grids, 3):
        ref, u = supplement_refs(m.net[j], m.heads[j], 2, 1, False)
        torch.testing.assert_close(grid.refs[:, MID], ref[:, :-2])
        torch.testing.assert_close(grid.units[:, MID], 2*u-1)
        assert (grid.units.diff(dim=1) >= 0).all()
        assert (grid.units[1:, 0] >= grid.units[:-1, -1]).all()
        ids = torch.tensor([0, 4, 31, len(u)-1]).repeat(3, 1)
        lp = torch.tensor([.2, .6, .05, .15]).log().repeat(3, 1)
        obs = torch.randn(3, grid.refs.shape[-1])
        bins = torch.tensor([0., 7., 15.]).view(1, 3, 1).expand(1, 3, 5)
        units, weights, count = grid.refine(obs, ids, lp, bins, .1)
        assert (count[:, (0, -1)] == 1).all()
        assert (count[:, 1:3] >= 3).all() and (count[-1, 1:3] == 27).all()
        torch.testing.assert_close(weights.exp().sum(-1), lp.exp())
        x, logp = grid.pack(units, weights, count)
        torch.testing.assert_close(logp.exp().sum(-1), torch.ones(3))
        torch.testing.assert_close((x*logp.exp()).sum(-1), (units*weights.exp()).sum((1, 2)))
        assert (logp.isfinite().sum(-1) == count.sum(-1)).all()


@torch.no_grad()
def test_shared_range_chunk_boundaries(tree_case):
    model, _, _ = tree_case
    model.relative_tail = RelativeChannel()
    receiver = IntervalReceiver(model)
    grid = receiver.grids[0]
    n = 137
    ids = torch.randint(0, len(grid.units), (n*3, 3))
    signal = torch.randn(n*3, 2)
    obs = torch.randn(n*3, grid.refs.shape[-1])
    lp = torch.randn(n*3, 3).log_softmax(1)
    ranges = torch.rand(5, 3, 5)+6.
    receiver(3, obs, signal, ids, lp, ranges, .1)
    x, p = grid.pack(*grid.refine(obs, ids, lp, ranges, .1))
    expected = grid.layer(signal, x, p, ranges, .1)
    torch.testing.assert_close(torch.cat(receiver.parts[0]), expected, atol=2.e-7, rtol=1.e-5)


@torch.no_grad()
def test_one_transmission_two_attribute_decodes():
    model, attr, scene = setup()
    model.requires_grad_(False)
    receiver = IntervalReceiver(model)
    spec = Visit(scene.name, 0, 3, 915, 518, 10., ('a',))
    part, q = sample(scene, spec, 'mixed')
    packet, _ = allocated_packet(part, attr, q, 3, spec.snr, spec.draw, 2)
    original, trace = link(model, part, packet, spec)
    seen, decoded = [], []
    def watch(module, args, output):
        seen.append(output[0])
    def measure(raw):
        decoded.append(raw)
        return dict(views=[dict(name='a')])
    handle = model.register_forward_hook(watch)
    try:
        row = pair(model, receiver, attr, part, q, spec, 2, measure)
    finally:
        handle.remove()
    assert len(seen) == 1 and len(decoded) == 2
    assert torch.equal(original.unit, seen[0].unit)
    assert original.fields == seen[0].fields and row['uses'] == sum(row['fields'].values())
    assert sum(row['site_counts'].values()) == sum(trace.lengths[3:])*3*16
    assert all(x.isfinite().all() for x in decoded)
    assert not torch.equal(decoded[0][:, :3], decoded[1][:, :3])
    assert not any(receiver.parts)
