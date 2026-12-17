from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_keep import blocks, original_order
from gaussian_jscc.pair_frame import source_order
from gaussian_jscc.value_allocator import Sender, ValueAllocator, allocate, edges, gains
from gaussian_jscc.value_budget import Auction, block_costs
from gaussian_jscc.value_experiment import schedule, optimize
from gaussian_jscc import value_experiment as experiment
from gaussian_jscc.value_feedback import (PAIR, SINGLE, differences, examples, restore_rows,
                                           choose_probe, replay_loss)


def sender(n=331):
    torch.manual_seed(7142)
    valid = blocks(torch.ones(n, dtype=torch.bool))
    a = len(valid)
    return Sender(torch.randn(a, 256, 187), torch.rand(a, 256, 3), valid,
                  torch.randn(a, 187), torch.arange(a)[:, None])


def test_global_price_matches_enumeration():
    costs, _ = block_costs()
    rates = torch.tensor([0, 8, 24, 48])
    for n in (1, 3, 6):
        data = sender(n)
        actions = torch.tensor(list(product(range(4), repeat=n)))
        for seed in range(4):
            g = torch.Generator().manual_seed(seed)
            v = torch.randn(1, 256, 3, generator=g)
            scores = torch.cat((torch.zeros(n, 1), v[0, :n]), 1)
            solver = Auction(v, data.valid)

            def objective(a):
                return (scores[torch.arange(n), a].sum(1)
                        -price*(rates[a].sum(1)+6*a.amax(1)
                                +torch.from_numpy(costs)[(a > 0).sum(1)]))

            for price in (0., .001, .02, .05):
                chosen = solver.offer(price)
                assert not chosen[~data.valid].any()
                torch.testing.assert_close(objective(chosen[:, :n]).max(), objective(actions).max(),
                                           rtol=1.e-5, atol=1.e-6)


def test_ledger_and_unconstrained_regional_competition():
    n = 730
    data = sender(n)
    s = SimpleNamespace(raw=torch.empty(n), order=np.random.default_rng(3).permutation(n))
    values = torch.rand(*data.valid.shape, 3)
    values[0] -= 2
    values[1, :, 2] += 6
    values[2, 0, :] = torch.tensor([15., 2., 3.])
    solver = Auction(values, data.valid)
    ref = solver.charge(2*data.valid.long())
    for pct in (40, 70, 80, 90, 120):
        q, st = solver.solve(ref*pct//100)
        assert 0 < st['uses'] <= st['cap']
        assert not q[0].any() and q[2, 0] == 1 and (q[1] == 3).any()
        assert sum(AllocationUses(s, original_order(s, q), 3).fields.values()) == st['uses']
    assert solver.charge(torch.zeros_like(q)) == 0


def test_ghosts_and_compact_order():
    q = torch.zeros(3, 256, dtype=torch.long)
    q[0, :8] = torch.tensor([1, 2, 0, 3, 3, 0, 2, 1])
    q[2, :3] = torch.tensor([1, 3, 2])
    points = torch.arange(q.numel()).float()[:, None]
    ids = source_order(q.flatten().numpy())[0]
    active = q.flatten() > 0
    rx, clean = restore_rows(q, points[ids], points[active])
    assert torch.equal(rx, clean) and torch.equal(rx[active], points[active])
    assert not rx[~active].any()
    data = sender(515)
    donors, live, *_ = edges(data.points, data.xyz, data.valid, q)
    assert not live[1].any()
    rows = torch.arange(3)[:, None, None]
    assert (q[rows, donors][live] > 0).all()
    assert not (donors[live] == torch.arange(256)[None, :, None].expand_as(donors)[live]).any()
    assert live[0, 2].any()


def test_replay_distinguishes_conditional_pairs():
    data = sender()
    q = data.valid.long()
    q[0, 2] = 0
    y = torch.rand(2, len(PAIR), 3)
    diff = differences(PAIR, y, 10)
    # 固定邻居为 q1 时，两个方向各增加一次直接 q1 到 q3 的比较。
    assert len(diff) == 8
    for origin, col, k, measured, _ in diff:
        alt = list(origin)
        alt[col] = k
        l, r = PAIR.index(origin), PAIR.index(tuple(alt))
        torch.testing.assert_close(measured, ((y[:, l]-y[:, r])*10).mean(0))
    samples = examples(data, q, .6, [2, 3], diff)
    samples += examples(data, q, 1.2, [7], differences(SINGLE, y[:, :4], 10))
    net = ValueAllocator()
    loss = replay_loss(net, samples, 'cpu')
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    first, chosen, stats, value = allocate(net, data, 13000, .8, 1)
    assert chosen.shape == q.shape and not chosen[~data.valid].any()
    assert stats['uses'] <= stats['cap']
    rng = torch.Generator().manual_seed(6)
    labels = torch.randn(2, 256, 7)
    ids = choose_probe(data, q, value, labels, None, 0., 'reopen', rng, set())
    assert ids == [2]
    result = optimize(net, torch.optim.AdamW(net.parameters(), 1.e-4), data, data.condition(first, .8, 10.),
                      labels, samples, 2, rng)
    assert result['updates'] == 1 and result['exact'] > 0


def test_fixed_clean_branch_and_schedule():
    x = torch.randn(5, 7)
    first = gains(x)
    x[:, -1] += .5
    torch.testing.assert_close(gains(x)-first, torch.full_like(first, .5))
    rows = [schedule(i, 42) for i in range(48)]
    assert Counter(r[0] for r in rows) == {'truck': 24, 'playroom': 24}
    for name in ('truck', 'playroom'):
        for phase in ('joint', 'context'):
            seq = [r for r in rows if r[:2] == (name, phase)]
            assert len(seq) == 10 and all(.5 <= r[2] <= 1.2 for r in seq)
            for row in seq:
                assert Counter(row[3]) == {
                    'reopen': 2, 'pair': 1, 'error': 1, 'boundary': 1, 'support': 2, 'region': 1}


def test_fresh_comparisons_are_replayed_even_with_full_history():
    for size in (53, 512, 1024):
        for steps in (28, 35):
            rng = torch.Generator().manual_seed(910)
            windows = experiment.replay_windows(size, 53, steps, rng)
            assert len(windows) == steps
            assert all(len(row) == len(set(row)) == 24 for row in windows)
            seen = {k for row in windows for k in row}
            assert set(range(size-53, size)) <= seen <= set(range(size))
            assert len(seen) == min(size, steps*24)
    assert experiment.replay_windows(0, 0, 30, rng) == []


def test_resume_at_validation_does_not_repeat_training(tmp_path, monkeypatch):
    args = SimpleNamespace(out=tmp_path/'fit', views=32, probe_views=8, batch=20, resume=True,
                           seed=17291, lr=.00015, manifest=None, root=None)
    scenes = [SimpleNamespace(name=name, raw=torch.empty(14, 0), order=np.arange(14)) for name in experiment.TRAIN]
    records = {s.name: {'ply_sha256': s.name} for s in scenes}
    calls, validations = [], []
    monkeypatch.setattr(experiment, 'sources', lambda *a: iter(scenes))
    monkeypatch.setattr(experiment, 'prepare_sender', lambda *a: None)

    def update(args, index, *rest):
        calls.append(index)
        return rest[-1]+1

    def evaluate(args, done, *rest):
        validations.append(done)
        if len(validations) == 1:
            raise InterruptedError
        return abs(done-28)

    monkeypatch.setattr(experiment, 'fit_round', update)
    monkeypatch.setattr(experiment, 'validate', evaluate)
    config = SimpleNamespace(attribute_batch=48)
    with pytest.raises(InterruptedError):
        experiment.train(args, None, None, records, config, None, torch.nn.Linear(2, 1), {})
    experiment.train(args, None, None, records, config, None, torch.nn.Linear(2, 1), {})
    assert calls == list(range(48)) and validations == [8, 8, 28, 48]
    assert experiment.load(args.out/'selected.pt')['done'] == 28
    assert experiment.read(args.out/'complete.json')['updates'] == 48
