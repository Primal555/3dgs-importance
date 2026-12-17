from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_wire_calibration import (BASE, TRIALS, Replay, Transmission, apply_factors,
                                                   check_endpoint, select_factors)
from gaussian_jscc.context_wire_experiment import METRICS, summarize, verify_trial
from gaussian_jscc.online_geometry_scene import BLOCK, decoded_scene
from gaussian_jscc.progressive_allocation_codec import allocated_packet
from test_cooperative_link import build


@pytest.mark.parametrize('layout', ['q1', 'q2', 'q3', 'mixed', 'empty_block'])
@torch.no_grad()
def test_cached_components_match_reception_and_folded_decoder(layout):
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.random.default_rng(92).permutation(len(scene.raw))
    attr = endpoints['native']
    for head in attr.wire_repair.layers:
        for linear in [head.own[-1], head.context.readout[-1]]:
            linear.weight.normal_(0., .05)
            linear.bias.normal_(0., .05)
    levels = torch.randint(0, 4, (len(scene.raw),))
    if layout.startswith('q'):
        levels.fill_(int(layout[-1]))
    else:
        levels[:BLOCK] = 0 if layout == 'empty_block' else 1
        levels[-11:] = 2
    q = torch.empty_like(levels)
    q[scene.order] = levels
    tx = Transmission(attr, scene, q, 1, 2)
    for seed in (453, 732):
        original, _ = allocated_packet(scene, attr, q, 3, 10., seed, 1)
        p = tx.draw(attr, seed)
        torch.testing.assert_close(original.received, p.received, atol=1.e-5, rtol=2.e-5)
        assert original.attribute_uses == p.attribute_uses
    geom = scene.geom
    rx = SimpleNamespace(frame=torch.cat([geom.lower, geom.span*1.05]), power=.099,
                         unit=torch.tensor(p.points, dtype=torch.float32)+.001,
                         gains=p.gains*1.02)
    cache = Replay(attr, p, rx, 2)
    for tier in range(1, int(p.tiers.max())+1):
        report = cache.errors(tx.clean, tier)
        assert report['real_dimensions'] == int((p.tiers >= tier).sum())*attr.segment_widths[tier-1]
        pairs = [BASE, (0., 0.), (1.5, .5), (.5, 0.)]
        measured = cache.scenarios(tier, pairs)
        for candidate, raw in zip(pairs, measured):
            tuned = deepcopy(attr)
            apply_factors(tuned, [candidate if i == tier else BASE for i in (1, 2, 3)])
            expected = decoded_scene(tuned, p, rx, 2)
            torch.testing.assert_close(expected, raw, rtol=2.e-5, atol=1.e-5)
        cleaned = decoded_scene(attr, tx.clean, replace_power(rx), 2)
        torch.testing.assert_close(cleaned, decoded_scene(tuned, tx.clean, replace_power(rx), 2))
    with pytest.raises(ValueError):
        check_endpoint(endpoints['cooperative'])


def replace_power(rx):
    return SimpleNamespace(**{**vars(rx), 'power': 0.})


def test_shared_selection_normalizes_baseline_and_excludes_test():
    def make(base, losses):
        scores = [dict(factors=list(p), loss=base*losses.get(p, 2.)) for p in TRIALS]
        return dict(split='train', segments={str(k): dict(candidates=scores) for k in (1, 2, 3)})
    a = make(1., {BASE: 1., (.5, 1.): .8})
    b = make(100., {BASE: 1., (.5, 1.): 1.1})
    assert select_factors([a, b])['factors'] == [[.5, 1.]]*3
    b['split'] = 'test'
    with pytest.raises(ValueError):
        select_factors([a, b])


def test_pairing_only_uses_same_receipt_and_checks_historical_layout():
    def score(value):
        return dict(views=[dict(name='v1')], **{k: value for k in METRICS})
    fields = {'attributes': 48, 'gain': 18}
    saved = dict(scores=dict(learned6=score(33.)), draw=52, tier_sha256='same',
                 fields=fields, uses=66, snr_db=10.)
    assert verify_trial(saved, 52, 'same', fields, score(32.))['photo_psnr'] == -1.
    with pytest.raises(ValueError):
        verify_trial(saved, 52, 'same', dict(attributes=48), score(32.))
    with pytest.raises(ValueError):
        verify_trial(saved, 52, 'other', fields, score(32.))
    out = summarize([dict(original=score(32.), calibrated=score(32.5), finite_attribute=score(34.),
                          fields=fields, uses=66, tier_sha256='same', views=['v1'])])
    assert out['calibrated_minus_original']['source_psnr'] == [.5]
    assert out['finite_attribute_minus_original']['photo_psnr'] == [2.]
