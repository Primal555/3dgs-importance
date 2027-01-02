from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_keep import blocks, original_order
from gaussian_jscc.priority_frontier import Frontier, JointValue, comparisons, describe_choices, fit
from gaussian_jscc import priority_frontier_experiment as experiment
from gaussian_jscc.online_geometry_training import digest, load, read, write
from gaussian_jscc.priority_cache import RenderTargets
from gaussian_jscc.priority_reallocation import project


def example(seed=19):
    n = 7*256+43
    valid = blocks(torch.ones(n, dtype=torch.bool))
    generator = torch.Generator().manual_seed(seed)
    scores = torch.randn((*valid.shape, 3), generator=generator, dtype=torch.double)
    scores[..., 1:] -= torch.tensor([.4, .8])
    ids = torch.arange(256).expand(len(valid), -1)
    ids = torch.stack(((ids+1) % 256, (ids+2) % 256), -1)
    data = SimpleNamespace(valid=valid, ids=ids, edges=torch.ones_like(ids).float())
    scene = SimpleNamespace(raw=range(n), order=np.random.default_rng(seed).permutation(n))
    return scene, data, scores


@pytest.mark.parametrize('ties', [False, True])
def test_full_ledger_and_nested_reactivation(ties):
    scene, data, scores = example()
    if ties:
        scores = scores.round()
    valid = data.valid

    def cost(q):
        return sum(AllocationUses(scene, original_order(scene, q), 3).fields.values())

    cap = cost(2*valid.long())*8//10
    free = project(scores, valid, cap)
    curve = Frontier(scores, valid, cap, free)
    counts = curve.counts(2)
    assert counts[0] < curve.center < counts[-1] and set(counts) <= set(curve.counts(8))
    previous = torch.zeros_like(valid)
    for k in counts:
        option = curve.at(k)
        q = option.tiers
        assert not q[~valid].any() and not (previous & (q == 0)).any()
        assert int((q > 0).sum()) == option.kept == k
        assert cost(q) == option.uses <= free[1] <= cap and free[1]-option.uses < 30
        assert cost((q > 0).long()) == option.base
        expected, uses = free if option.original else project(scores, valid, free[1], keep=q > 0)
        assert uses == option.uses and torch.equal(q, expected)
        previous = q > 0
    # 旧自由名单中被关掉的点能重新进入，也能在下一预算再次竞争。
    assert (previous & (free[0] == 0)).any()


def test_sender_features_match_point_sum_and_ignore_tail():
    scene, data, bids = example()
    cap = 54000
    curve = Frontier(bids, data.valid, cap, project(bids, data.valid, cap))
    layouts = [curve.at(i) for i in curve.counts(2)]
    x = describe_choices(bids, data, layouts, device='cpu', chunk=1)
    bids[~data.valid] = 100
    y = describe_choices(bids, data, layouts, device='cpu', chunk=32)
    assert torch.equal(x, y)
    for i, layout in enumerate(layouts):
        q = layout.tiers
        for level in range(3):
            assert x[i, level, 0].item() == pytest.approx((q > level).sum().item()/len(scene.raw))
            neighbors = q[torch.arange(len(q))[:, None, None], data.ids]
            contact = ((q > 0).unsqueeze(-1) & (neighbors > level)).double().sum()/2
            assert x[i, level, -1].item() == pytest.approx(float(contact)/len(scene.raw))


@pytest.mark.parametrize('more', [False, True])
def test_equal_cost_feedback_can_prefer_either_action(more):
    _, data, scores = example()
    cap = 52000
    curve = Frontier(scores, data.valid, cap, project(scores, data.valid, cap))
    options = [curve.at(i) for i in curve.counts(2)]
    stats = describe_choices(scores, data, options, device='cpu', chunk=2)
    base = [v.base for v in options]
    d = 1+(-.8 if more else .8)*stats[:, 0, 0]
    measured = d[:, None, None].expand(-1, 3, 4)
    cell = comparisons(stats, base, cap, measured)
    net, debug = fit([cell])
    assert debug['after']['loss'] < debug['before']['loss']
    assert all(v > 0 for v in debug['before']['gradients'][0])
    assert net.choose(stats, options) == (len(options)-1 if more else 0)
    assert torch.allclose(cell['y'], comparisons(stats, base, cap, 3*measured)['y'])
    with pytest.raises(ValueError):
        comparisons(stats, base[::-1], cap, measured)
    with pytest.raises(ValueError):
        comparisons(stats, base, cap, measured*torch.nan)


def test_free_replay_is_tie_breaker_and_rejects_mismatched_list():
    _, data, bids = example()
    cap = 50000
    q, uses = project(bids, data.valid, cap)
    curve = Frontier(bids, data.valid, cap, (q, uses))
    options = [curve.at(i) for i in curve.counts(2)]
    assert options[JointValue().choose(torch.zeros(len(options), 3, 4), options)].original
    mask = q.flatten()
    i, j = int((mask > 0).nonzero()[0]), int((mask == 0).nonzero()[0])
    mask[j], mask[i] = mask[i].clone(), 0
    with pytest.raises(ValueError):
        Frontier(bids, data.valid, cap, (q, uses))


def test_target_transfer_preserves_ssim_and_source_components():
    cam = object()
    image = torch.rand(3, 19, 21)
    ref = SimpleNamespace(white_background=False, degree=3, get=lambda c, d: image)
    targets = RenderTargets([cam], ref, 'cpu', None, float('inf'))
    other = targets.to('cpu')
    assert torch.equal(targets.components(image/2, targets.get(cam, 'cpu')),
                       other.components(image/2, other.get(cam, 'cpu')))


def test_all_cells_fit_only_training_views_and_restore_model(tmp_path):
    scene, data, bids = example()
    plan = dict(schedule=[])
    records = {n: dict(train_view_names=list('abc'), validation_view_names=['v'],
                       test_view_names=['t']) for n in experiment.TRAIN}
    for pct in experiment.PERCENTS:
        plan['schedule'].append([dict(name=n, percent=pct, panels=[['a'], ['b'], ['c']])
                                 for n in experiment.TRAIN])
    proof = dict(objective=dict(clean_photo_weight=1., lambda_s=1/3))
    for name in experiment.TRAIN:
        folder = tmp_path/'collect'/name
        hashes = {}
        for task in experiment.schedule(plan, name, records[name]):
            cap = 650*task['percent']
            path = folder/("b%d" % task['percent'])/'feedback.pt'
            path.parent.mkdir(parents=True)
            curve = Frontier(bids, data.valid, cap, project(bids, data.valid, cap))
            choices = [curve.at(i) for i in curve.counts(2)]
            rows = experiment.describe(scene, choices, cap)
            stats = describe_choices(bids, data, choices, device='cpu', chunk=4)
            measured = torch.zeros(len(rows), 3, 4, 3, dtype=torch.double)
            measured[..., 0] = stats[:, 0, 0, None, None]+1
            experiment.save(path, dict(rows=rows, proof=proof, task=task, cap=cap,
                                       measured=measured, stats=stats, distortion=measured[..., 0]))
            hashes[str(task['percent'])] = digest(path)
        write(folder/'complete.json', hashes)
    experiment.train_value(tmp_path, proof, plan, records)
    assert len(read(tmp_path/'fit.json')['cells']) == 15
    learner = JointValue()
    learner.load_state_dict(load(tmp_path/'selected.pt')['state'])
    assert learner.choose(stats, choices) == 0
    with pytest.raises(ValueError, match='留出'):
        experiment.schedule(plan, 'drjohnson', records['truck'])
    plan['schedule'][0][0]['panels'][0] = ['t']
    with pytest.raises(ValueError, match='测试'):
        experiment.schedule(plan, 'truck', records['truck'])


def test_sender_reconsiders_all_points_without_photos_or_archives(monkeypatch):
    scene, data, bids = example()
    cap = 51000
    free = project(bids, data.valid, cap)
    policy = SimpleNamespace(data=data)
    args = SimpleNamespace(device='cpu', policy_blocks=3)
    monkeypatch.setattr(experiment, 'anchor_for_cap', lambda *a: (free[0], bids))
    monkeypatch.setattr(experiment.exchange, 'decisions',
                        lambda *a: (dict(second=free), {}, bids, bids))
    model = JointValue()
    with torch.no_grad():
        model.curve.fill_(-50)
        model.curve[:, 0] = torch.tensor([1., 0., 0.])
    bundle = [None]*4+[dict(gaps=(.4, .4)), None, None]
    chosen, options, report = experiment.allocate(model, policy, bundle, None, None, cap, 80, args)
    assert chosen.kept == max(v.kept for v in options)
    assert chosen.kept > (free[0] > 0).sum()
    assert report['choice'] == len(options)-1
    assert experiment.describe(scene, options, cap)[-1]['uses'] == chosen.uses
    with torch.no_grad():
        model.curve[:, 0] = torch.tensor([0., 1., 2.])
    other, _, _ = experiment.allocate(model, policy, bundle, None, None, cap, 80, args)
    assert other.kept < (free[0] > 0).sum()


def test_resume_preserves_paired_measurements_and_rejects_changed_draw(tmp_path, monkeypatch):
    scene, data, bids = example()
    scene.name = 'truck'
    free = project(bids, data.valid, 50000)
    curve = Frontier(bids, data.valid, 50000, free)
    option = curve.at(curve.counts(2)[0])
    row = experiment.describe(scene, [curve.free, option], 50000)[1]
    slots = experiment.reference_slots(free[0])
    task = dict(percent=80, first_draw=123, panels=[['a'], ['b'], ['c']])
    draws = []

    class Packet:
        def __init__(self, *args):
            self.cache = SimpleNamespace(slots=experiment.reference_slots(option.tiers),
                                         attr=SimpleNamespace(prefix_widths={3: 96}), shape=(5, 48),
                                         noise=torch.empty(1), align=[None], start_draw=draws.append)

        def measure(self, index):
            assert index == 0 and self.cache.align[0] is not None
            assert self.cache.noise.shape == (*option.tiers.shape, 96)
            return torch.tensor([float(draws[-1]), self.cams, self.ref])

    def attach(packet, panel, host):
        packet.cams, packet.ref = panel, panel+1

    monkeypatch.setattr(experiment, 'PairedPackets', Packet)
    inputs = scene, None, option, row, task, slots, SimpleNamespace(attach=attach), tmp_path
    result = experiment.sample(*inputs, 16, False)
    assert draws == [123+8192*i for i in range(12)]
    assert result[:, 0, 1].tolist() == [0, 1, 2]
    assert torch.equal(result, experiment.sample(*inputs, 48, True)) and len(draws) == 12
    task['first_draw'] += 1
    with pytest.raises(ValueError, match='断点'):
        experiment.sample(*inputs, 16, False)
