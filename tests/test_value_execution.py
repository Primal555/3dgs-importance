from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.center_link import noise
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_keep import original_order
from gaussian_jscc.sibling_position_channel import band_rows
from gaussian_jscc.value_execution import Layout, changed_blocks
from gaussian_jscc.value_allocator import ValueAllocator
from gaussian_jscc.value_feedback import (SINGLE, SUPPORT, REGION, choose_probe, differences, examples,
                                          intervene, replay_loss)
from gaussian_jscc.value_noise import Coupling


def test_rebuild_packet_with_empty_blocks_and_tails():
    rng = torch.Generator().manual_seed(512)
    base = torch.randint(4, (9, 256), generator=rng)
    base[2] = 0
    base[-1, 7:] = 0
    ref = Layout.from_plan(base)
    for i in (0, 2, 8):
        for count in (0, 1, 2, 3, 4, 7, 8, 31, 32, 33, 255, 256):
            q = base.clone()
            q[i] = 0
            q[i, :count] = 2
            edited = Layout.from_plan(q, ref, i)
            full = Layout.from_plan(q)
            np.testing.assert_array_equal(edited.ids, full.ids)
            np.testing.assert_array_equal(edited.counts, full.counts)
            sizes = band_rows(full.counts)
            for j in range(8):
                assert len(edited.slots[17+2*j]) == sizes[j]
                assert len(edited.slots[40+j]) == (sum(full.counts >= (2 << j)) if j < 3
                                                  else (sizes[j]+31)//32)
            assert len(edited.slots[1]) == sizes[8]+sizes[9]
            assert len(edited.slots[2]) == (sizes[8]+31)//32+(sizes[9]+31)//32
            for off, rows in edited.slots.items():
                assert len(rows) == len(np.unique(rows))
                np.testing.assert_array_equal(rows, full.slots[off])


def test_noise_follows_unchanged_subtrees_and_restores_default():
    q = torch.ones((5, 256), dtype=torch.long)
    q[0, :3] = 0
    a = Layout.from_plan(q)
    q[0, 0] = 3
    b = Layout.from_plan(q)
    pair = Coupling(a.slots, b.slots, q.numel())
    for offset in (0, 1, 12, 16, 17, 19, 25, 33, 34, 37, 42, 100000010):
        x, y = a.slots[offset], b.slots[offset]
        _, l, r = np.intersect1d(x, y, return_indices=True)
        def draw(slots):
            return noise(torch.empty((len(slots), 4)), 1000+offset, 10.)
        old = draw(x)
        with pair.draw(1000):
            new = draw(y)
            assert len(torch.unique(new, dim=0)) == len(new)
            torch.testing.assert_close(new[r], old[l], rtol=0., atol=0.)
        torch.testing.assert_close(old, draw(x), rtol=0., atol=0.)
    with pytest.raises(RuntimeError), pair.draw(1000):
        raise RuntimeError
    torch.testing.assert_close(old, draw(x), rtol=0., atol=0.)


def test_receiver_invalidates_other_blocks_and_global_inputs():
    q = torch.ones(4, 256, dtype=torch.long)
    q[1] = 0
    layout = Layout.from_plan(q)
    cache = SimpleNamespace(unit=torch.randn(1024, 3), frame=torch.ones(6),
                            gains=torch.rand(4, 3), sigma=np.float32(.5))
    rx = SimpleNamespace(unit=cache.unit[layout.ids], frame=cache.frame.clone(),
                         gains=cache.gains[layout.active], power=.5)
    def dirty():
        return changed_blocks(cache, rx, layout, 2, 'cpu').tolist()
    assert dirty() == [False, True, False]
    rx.unit[-1, 2] += .2
    assert dirty() == [False, True, True]
    rx.power = .4
    assert dirty() == [True, True, True]
    rx.power = .5
    rx.gains[0, 1] += 1
    assert dirty() == [True, True, True]


def test_direct_upgrade_uses_own_noise_spread():
    x = torch.zeros(2, 4, 3)
    x[:, 0, 0] = torch.tensor([100., -100.])
    x[:, 1, 0] = .25
    x[:, 2, 0] = .125
    d = differences(SINGLE, x, 8)
    assert len(d) == 6
    assert d[0][-1][0] < .1
    v = next(t for t in d if t[0] == (1,) and t[2] == 2)
    assert v[-2][0] == 1 and v[-1][0] > .99
    assert len(differences(SUPPORT, torch.zeros(2, 6, 3), 1)) == 9


def test_exact_region_uses_and_conditional_replay():
    from gaussian_jscc.value_allocator import Sender
    n = 256
    data = Sender(torch.randn(1, n, 187), torch.rand(1, n, 3),
                  torch.ones(1, n, dtype=torch.bool), torch.randn(1, 187), torch.zeros(1, 1, dtype=torch.long))
    scene = SimpleNamespace(raw=torch.empty(n, 0), order=np.arange(n))
    q = data.valid.long()
    q[0, 13] = 3
    def measure(layout):
        uses = sum(AllocationUses(scene, original_order(scene, layout), 3).fields.values())
        return torch.rand(2, 3), uses
    engine = SimpleNamespace(scene=scene, q=q, draws=[3, 4], measure=measure)
    net = ValueAllocator()
    rng = torch.Generator().manual_seed(12)
    for kind in ('region', 'support', 'pair'):
        ids = choose_probe(data, q, None, None, scene, .1, kind, rng, {3, 11})
        assert len(set(ids)) == len(ids) and not {3, 11}.intersection(ids)
        table, row = intervene(engine, ids, kind)
        if kind == 'region':
            assert all(len(action) == 5 for action in REGION)
            assert 13 not in ids and len(set(row['costs'])) == 1 and len(table) == 3
        if kind == 'support':
            assert np.shape(row['marginal_drop_by_draw']) == (2, 2)
        replay = examples(data, q, 1., ids, table)
        loss = replay_loss(net, replay, 'cpu')
        loss.backward()
        assert torch.isfinite(loss)
        net.zero_grad()


def test_worker_transfers_only_matching_paired_results(tmp_path):
    from gaussian_jscc.value_assist import publish, collect
    from gaussian_jscc.online_geometry_training import write
    from gaussian_jscc.budgeted_allocation_evaluation import tier_hash
    n = 256
    scene = SimpleNamespace(raw=torch.empty(n, 0), order=np.arange(n))
    q = torch.ones(1, n, dtype=torch.long)

    def measure(layout):
        uses = sum(AllocationUses(scene, original_order(scene, layout), 3).fields.values())
        return torch.randn(2, 3, dtype=torch.double), uses

    engine = SimpleNamespace(scene=scene, q=q, draws=[3, 4], measure=measure)
    folder = tmp_path/'rounds'/'009'
    folder.mkdir(parents=True)
    write(tmp_path/'plan.json', {'version': 'v2'})
    row = dict(scene='truck', layout_sha256=tier_hash(q), round=9, draws=engine.draws)
    ticket = publish(folder, row, ['image.png'])
    ids = [15, 33]
    table, report = intervene(engine, ids, 'support')
    report.update(family='support')
    write(folder/'assist_0.json', dict(ticket=ticket, record=report))
    assert collect(folder, 'old', 0, 'support', ids, engine) is None
    assert collect(folder, ticket, 0, 'support', [15, 34], engine) is None
    back, _ = collect(folder, ticket, 0, 'support', ids, engine)
    assert len(back) == len(table)
    for a, b in zip(back, table):
        torch.testing.assert_close(a[-2], b[-2])
        torch.testing.assert_close(a[-1], b[-1])
    report['costs'][0] += 1
    write(folder/'assist_0.json', dict(ticket=ticket, record=report))
    with pytest.raises(ValueError):
        collect(folder, ticket, 0, 'support', ids, engine)


@torch.no_grad()
def test_probe_against_full_real_packet(monkeypatch):
    from test_cooperative_link import build
    from gaussian_jscc import value_execution as execution
    from gaussian_jscc.context_joint_experiment import deliver
    from gaussian_jscc.online_geometry import OnlineGeometry
    from gaussian_jscc.vector_displacement import VectorDisplacement

    class CheckViews:
        def __init__(self, *args):
            pass

        def direct(self, x):
            return x.double().square().mean()

        def distortion(self, x, direct):
            self.rx = x
            return torch.stack((x.double().mean(), x.double().square().mean(), direct))

    monkeypatch.setattr(execution, 'Views', CheckViews)
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.random.default_rng(45).permutation(len(scene.raw))
    model = OnlineGeometry().eval()
    model.vector = VectorDisplacement(model).eval()
    attr = endpoints['native']
    q = torch.zeros((3, 256), dtype=torch.long)
    q[0] = 1
    q[2, :11] = 2
    engine = execution.ProbeBatch(model, attr, scene, q, [231], 2, None, None, decode_batch=2)
    engine.measure(q, prime=True)
    for block, slot, tier in [(1, 17, 3), (1, 17, 2), (1, 17, 1), (2, 5, 0), (0, 3, 2)]:
        alt = q.clone()
        alt[block, slot] = tier
        measured, uses = engine.measure(alt)
        layout = Layout.from_plan(alt)
        pair = Coupling(engine.layout.slots, layout.slots, q.numel())
        with pair.draw(231):
            rx, direct = deliver(model, attr, scene, alt, 231, 2, clean=True)
        torch.testing.assert_close(engine.views.rx, rx, rtol=2.e-5, atol=1.e-5)
        torch.testing.assert_close(measured[0, 2], engine.views.direct(direct))
        assert uses == sum(AllocationUses(scene, original_order(scene, alt), 3).fields.values())
        assert len(engine.variants) <= 2*len(engine.draws)
    assert engine.stats['clean_evaluations'] == 3


@torch.no_grad()
def test_wide_sender_preserves_attribute_draw_slots():
    from test_cooperative_link import build
    from gaussian_jscc.progressive_allocation_codec import allocated_packet
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.random.default_rng(9).permutation(len(scene.raw))
    attr = endpoints['native']
    q = torch.full((len(scene.raw),), 3, dtype=torch.long)
    for seed in (731, 955):
        ref, clean = allocated_packet(scene, attr, q, 3, 10., seed, 1, clean=True)
        large, direct = allocated_packet(scene, attr, q, 3, 10., seed, 1, clean=True, encode_batch=2)
        torch.testing.assert_close(ref.received, large.received, rtol=2.e-5, atol=1.e-5)
        torch.testing.assert_close(ref.gains, large.gains)
        torch.testing.assert_close(clean, direct, rtol=2.e-5, atol=1.e-5)
        assert ref.attribute_uses == large.attribute_uses


@torch.no_grad()
def test_tail_lookup_includes_partial_batches():
    from gaussian_jscc.context_center import CenterTail, tables, estimate
    from gaussian_jscc.center_refinement import Reception, Refinement
    fine = Refinement().eval()
    tail = CenterTail().eval().requires_grad_(False)
    lookup = tables(fine, tail)
    x = torch.rand(35, 3)
    span = torch.rand(3)
    rx = Reception(x+.0001, x+.0002, x+.00015, span, .1)
    lhs = estimate(fine, lookup, tail, x, span, rx, 10., 11, 6)
    rhs = estimate(fine, lookup[:2], tail, x, span, rx, 10., 11, 6)
    torch.testing.assert_close(lhs[0], rhs[0], rtol=0., atol=0.)
    assert lhs[1] == rhs[1]


def test_worker_handles_reverse_order_and_primary_claim(tmp_path, monkeypatch):
    from gaussian_jscc import value_assist
    from gaussian_jscc.online_geometry_training import write, read
    from gaussian_jscc.budgeted_allocation_evaluation import tier_hash

    rng = np.random.default_rng(75)
    n = 256
    scene = SimpleNamespace(name='truck', raw=torch.empty(n, 0), order=rng.permutation(n),
                            record={'train_view_names': ['view1']})
    scene.views = lambda selected: ({'view1': 'camera'}, None)
    plan = dict(version='v2', identity={}, ply={'truck': 'sha'}, assist=True, decode_batch=96)
    write(tmp_path/'plan.json', plan)
    folder = tmp_path/'rounds'/'009'
    folder.mkdir(parents=True)
    q = torch.randint(1, 4, (1, n))
    original = original_order(scene, q)
    np.save(folder/'tiers.npy', original.numpy())
    ticket = value_assist.publish(folder, dict(round=9, scene='truck', draws=[4, 8],
                                              layout_sha256=tier_hash(original)), ['view1'])
    queries = [['error', [0]], ['support', [12, 14]]]
    write(folder/'jobs.json', dict(ticket=ticket, queries=queries))
    write(folder/'local_0.json', dict(ticket=ticket))

    class Worker:
        def __init__(self, model, attr, s, layout, draws, batch, cams, ref, decode_batch):
            assert torch.equal(layout, q) and cams == ['camera']
            self.q, self.scene, self.draws, self.stats = layout, s, draws, {}

        def measure(self, layout, prime=False):
            if prime:
                return
            uses = sum(AllocationUses(scene, original_order(scene, layout), 3).fields.values())
            return torch.zeros(2, 3), uses

    monkeypatch.setattr(value_assist, 'ProbeBatch', Worker)
    monkeypatch.setattr(value_assist, 'sources', lambda *a: iter([scene]))
    def stop_on_done(path, payload):
        write(path, payload)
        if path.name == 'assisted.json':
            write(tmp_path/'complete.json', {})
    monkeypatch.setattr(value_assist, 'write', stop_on_done)
    args = SimpleNamespace(out=tmp_path, manifest=None, root=None)
    value_assist.assist(args, None, None, {'truck': {'ply_sha256': 'sha'}},
                        SimpleNamespace(attribute_batch=16), {}, 'v2')
    assert not (folder/'assist_0.json').exists()
    assert read(folder/'assist_1.json')['record']['comparisons'] == 9
