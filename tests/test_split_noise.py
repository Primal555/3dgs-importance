import numpy as np
import pytest
import torch

from gaussian_jscc.detail_reliability_experiment import transmit
from gaussian_jscc.geometry_rounds import RangeEvidence, detail_heads
from gaussian_jscc.lower_jscc import network
from gaussian_jscc.lower_precision import ScalePrecision
from gaussian_jscc.observation_reliability import ObservationTrust
from gaussian_jscc.point_correction_value import PointValue
from gaussian_jscc.range_curve import CurveRangeJSCC
from gaussian_jscc.range_experiment import write
from gaussian_jscc.receiver_world_risk import WorldCorrection, leaf_paths
from gaussian_jscc.shared_displacement import SplitTrust
from gaussian_jscc.shared_split_experiment import leaf_cost, split_example
from gaussian_jscc.sibling_position_channel import analyze
from gaussian_jscc.split_noise_audit import measure, summarize, tail, verify_regions
from gaussian_jscc.split_noise_data import jobs, positions, resample
from gaussian_jscc.split_noise_experiment import collect, pair_candidates, read_rows, schedule


@pytest.mark.parametrize('db', [5., 7.25, 10., 15.])
@torch.no_grad()
def test_repeated_awgn_exactly_matches_direct_signals(db):
    torch.manual_seed(29)
    net = network()
    heads = detail_heads(net)
    ranges = CurveRangeJSCC()
    for p in ranges.sender.parameters():
        if p.requires_grad:
            p.add_(torch.randn_like(p)*.03)
    frozen = (ranges, ScalePrecision(), RangeEvidence(), None), net, heads
    counts = np.array([200, 193, 256, 9])
    points = np.random.default_rng(18).integers(65536, size=(counts.sum(), 3))/65535.
    truth = analyze(points, counts)[:8]
    clean = transmit(frozen, truth, counts, db, 0, clean=True)
    samples = []
    for seed in (192, 256):
        direct = transmit(frozen, truth, counts, db, seed)
        result = resample(clean, counts, heads, db, seed)
        torch.testing.assert_close(result, direct, rtol=0, atol=0)
        samples.append(result)
    assert all(not torch.equal(a, b) for a, b in zip(samples[0][:3], samples[1][:3]))
    assert all(not torch.equal(a, b) for a, b in zip(samples[0][3], samples[1][3]))
    with pytest.raises(ValueError, match='range'):
        resample((clean[0], clean[1][:-1], *clean[2:]), counts, heads, db, 192)


def test_layout_folds_are_spatially_disjoint_and_have_nonoverlapping_noise():
    plans = list(jobs(16, 8, 3, 6))
    seeds, blocks = set(), {s: set() for s in ('train', 'valid', 'test')}
    assert len({j['layout'] for j in plans}) == len(plans)
    for job in plans:
        if job['scene'] == 'drjohnson':
            assert job['split'] == 'test'
        for i, start in enumerate(positions(job['split'], job['layout'], 2208, 16)):
            blocks[job['split']].update(range(start, start+32))
            for repeat in range(job['repeats']):
                draw = job['seed']+(i*32+repeat)*64
                for s in (draw, draw+100000000):
                    assert s % 64 == 0 and s not in seeds
                    seeds.add(s)
    assert sum(map(len, blocks.values())) == len(set.union(*blocks.values()))
    with pytest.raises(ValueError):
        positions('train', 2, 100, 16)
    with pytest.raises(ValueError):
        list(jobs(1, 1, 1, 1))


def test_reject_mismatched_clean_sources(tmp_path):
    job = dict(split='train', scene='truck', layout=23, seed=128, repeats=2, snrs=[5.])
    rows = [dict(scene='truck', split='train', layout=23, seed=128+i*64, window=0,
                 repeat=i, snr=5., start=20, points=4000, gain_uses=42, geometry_fields={})
            for i in range(2)]
    directory = tmp_path/'train'/'23'
    directory.mkdir(parents=True)
    path = directory/'rows.json'
    write(path, rows)
    assert len(read_rows(tmp_path, job)[0]) == 2
    for key in ('seed', 'start', 'points', 'snr', 'gain_uses', 'layout'):
        bad = [rows[0], dict(rows[1], **{key: 101})]
        write(path, bad)
        with pytest.raises(ValueError):
            read_rows(tmp_path, job)


def test_same_axis_pairs_keep_opposite_outcomes_and_equal_update_budget():
    a = torch.ones(3, 5)
    cost = torch.tensor([[-1., 0., 2., 1., -1.], [3., 1., -3., 5., 0.], [4., 2., 1., 1., -4.]])
    b = cost-a
    shifts = torch.arange(1, 16).view(3, 5)/100.
    pairs, priority = pair_candidates(a, b, shifts)
    assert pairs.tolist() == [[0, 10], [7, 2]]
    assert torch.all(priority > 0)
    draws, coeff = schedule(a.flatten(), b.flatten(), torch.arange(5), pairs, priority,
                            4, torch.Generator().manual_seed(109))
    assert all(v.shape == (4, 1024) for v in draws.values())
    assert int(draws['fixed'].max()) < 5
    assert torch.equal(draws['paired'][:, :768], draws['refresh'][:, :768])
    good, bad = draws['paired'][:, 768:].reshape(-1, 2).T
    assert torch.equal(good % 5, bad % 5)
    assert torch.all(coeff[good].sum(1) < 0) and torch.all(coeff[bad].sum(1) > 0)
    with pytest.raises(ValueError):
        pair_candidates(a[:1], b[:1], shifts[:1])


def test_overlapping_windows_are_rejected_even_when_layouts_differ(tmp_path):
    plans = []
    for layout, split in enumerate(['train', 'test']):
        job = dict(split=split, layout=layout, scene='truck', seed=64*layout, repeats=1, snrs=[5.])
        p = tmp_path/split/str(layout)
        p.mkdir(parents=True)
        write(p/'rows.json', [dict(**job, window=0, repeat=0, start=31*layout, snr=5.)])
        plans.append(job)
    with pytest.raises(ValueError, match='Morton block'):
        verify_regions(tmp_path, plans)


def test_large_correction_diagnostic_measures_signed_cost_and_preserved_benefit():
    gate = torch.tensor([.01, 1., .5, 1.])
    a = torch.ones(4)
    b = torch.tensor([1., -3., 1., -5.])
    result = tail(gate, a, b, torch.tensor([.1, -.15, .09, .04]))
    assert result['harmful'] == result['useful'] == 1
    assert result['accepted_harmful'] == 0 and result['accepted_useful'] == 1
    assert result['harm'] == pytest.approx(.0101)
    assert result['benefit'] == 2.
    assert result['all_harm'] == pytest.approx(.7601)


def test_streaming_subtrees_equal_natural_window_evaluation(tmp_path):
    torch.manual_seed(41)
    ranker, point, model = ObservationTrust(), PointValue(), SplitTrust()
    rows, weights = leaf_paths(np.array([203, 82, 19, 255, 217]))
    n = int(rows.max())+1
    inputs, paths, examples = [], [], []
    for i in range(2):
        x, c = torch.rand(3*n, 82)*.1, torch.rand(3*n, 4)
        ref = torch.randn(len(rows), 3)
        world = WorldCorrection(rows, weights.float(), torch.rand(n, 3), ref, ref.square().sum(1).mean())
        loc = tmp_path/f'{i}.pt'
        torch.save((x, c, vars(world)), loc)
        paths.append((dict(seed=i), loc))
        inputs.append((dict(seed=i), x, c, world))
        examples.append(split_example(ranker, x, c, world)[0])
    x, a, b, shifts, trees, first, pairs, _, _ = collect([paths], ranker)
    assert torch.equal(x[first], examples[0][0])
    assert torch.equal(pairs[:, 0] % (3*n), pairs[:, 1] % (3*n))
    assert ((a+b)[pairs[:, 0]] < 0).all() and ((a+b)[pairs[:, 1]] > 0).all()
    for example, forest in zip(examples, trees[0]):
        expected = leaf_cost(model, example)
        actual = torch.cat([leaf_cost(model, tree) for tree in forest])
        torch.testing.assert_close(actual, expected)
    measured = summarize(measure(inputs, dict(model=model), ranker, point))
    score = torch.stack([leaf_cost(model, example).mean() for example in examples]).mean()
    assert measured['results']['model']['split']['normalized_mse'] == pytest.approx(score.item())
