from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.context_keep import Inputs
from gaussian_jscc.context_curve_experiment import SCENES, specs_for
from gaussian_jscc.priority_large import (HELDOUT, ORDER, PERCENTS, TRAINING, assignment, compact,
                                         pool, update)
from gaussian_jscc.priority_large_experiment import fetch, ledger, restore
from gaussian_jscc.priority_reallocation import AllocationDelta, sender_inputs
from gaussian_jscc.priority_second_pass import two_passes
from test_priority_reallocation import fixture, cost


def test_balanced_training_plans_and_disjoint_draws():
    records = dict(train_view_names=list(range(77)), validation_view_names=[80, 81], test_view_names=[82])
    draws = set()
    for name in TRAINING:
        budgets = []
        for sweep in range(1, 6):
            item = assignment(name, sweep, 42, records)
            assert item == assignment(name, sweep, 42, records)
            assert sorted(sum(item['panels'], [])) == records['train_view_names']
            assert list(map(len, item['panels'])) == [26, 26, 25]
            budgets.append(item['percent'])
            for k in [*range(12), 100, 101, 102]:
                seed = item['first_draw']+8192*k
                assert seed not in draws
                draws.add(seed)
        assert sorted(budgets) == sorted(PERCENTS)
    for s in HELDOUT:
        with pytest.raises(ValueError):
            assignment(s, 1, 42, records)
        with pytest.raises(ValueError):
            fetch(None, None, s)
    with pytest.raises(ValueError):
        assignment('truck', 1, 42, dict(records, test_view_names=[7]))
    cfg = SimpleNamespace(seed=77, validation_views=2)
    for name in ORDER:
        scene = SimpleNamespace(name=name, record=records, blocks=3)
        split = 'test' if name in HELDOUT else 'validation'
        visits = specs_for(scene, split, cfg, 3, scenes=ORDER)
        if name in SCENES:
            assert visits == specs_for(scene, split, cfg, 3)
        for v in visits:
            assert v.draw not in draws
            draws.add(v.draw)


def test_training_uses_first_layout_context_and_exact_joint_ledger():
    scene, valid, base, bids = fixture()
    data = Inputs(torch.randn(*base.shape, 187), valid, valid.sum(1),
                  torch.randint(256, (*base.shape, 3)), torch.rand(*base.shape, 3))
    net = AllocationDelta(199, .18)
    with torch.no_grad():
        net.net[-1].weight.normal_()
    for pct in PERCENTS:
        cap = cost(scene, 2*valid.long())*pct//100
        args = (net, data, base, bids, cap, (.6, .8), 'cpu')
        output, x, scores = two_passes(*args, training=True)
        assert scores.shape == bids.shape and torch.isfinite(scores).all()
        torch.testing.assert_close(x, sender_inputs(data, output['first'][0], 'cpu'))
        normal = two_passes(*args)
        for key, (q, spent, _) in output.items():
            assert torch.equal(normal[key][0], q)
            assert sum(ledger(scene, q, spent, cap).values()) == spent
            with pytest.raises(ValueError):
                ledger(scene, q, spent+1, cap)


def test_balanced_compaction_and_resumed_optimizer(tmp_path):
    x = torch.randn(3, 256, 6)
    valid = torch.ones(3, 256, dtype=torch.bool)
    valid[-1, -1] = False
    pairs = torch.tensor([[5, 585, 1], [430, 5, 2], [256, 585, 0]])
    def data(features, n):
        return compact(features, valid, (pairs[:n], torch.zeros(n), torch.ones(n), torch.arange(1., n+1)))
    inputs = [data(x, 3), data(x+7, 1)]
    values, p, _, _, w = pool(inputs, 'cpu')
    torch.testing.assert_close(w[:3].sum(), w[3:].sum())
    torch.testing.assert_close(values[p[:3, :2]], x.flatten(0, 1)[pairs[:, :2]])
    torch.testing.assert_close(values[p[3, :2]], x.flatten(0, 1)[pairs[0, :2]]+7)
    assert len(values) == 6
    net = AllocationDelta(6, .18)
    opt = torch.optim.AdamW(net.parameters(), lr=.0002)
    with torch.no_grad():
        info = update(net, opt, inputs, 31, 2)
    assert info['steps'] == 2 and net.net[-1].weight.abs().sum() > 0
    path = tmp_path/'round.pt'
    torch.save(dict(plan={}, parent='prev', state=net.state_dict(), optimizer=opt.state_dict(),
                    training=info), path)
    update(net, opt, inputs, 32, 2)
    expected = net(x).detach()
    with pytest.raises(ValueError):
        restore(path, {}, 'other', net, opt)
    assert restore(path, {}, 'prev', net, opt) == info
    update(net, opt, inputs, 32, 2)
    torch.testing.assert_close(net(x), expected)
