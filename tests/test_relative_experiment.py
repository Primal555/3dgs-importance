from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_center import CenterTail, tables
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import Source
from gaussian_jscc.online_geometry_training import Visit
from gaussian_jscc.relative_channel import RelativeChannel
from gaussian_jscc.relative_experiment import (LAYOUTS, checkpoint, render_pair, restore,
                                               sample, schedule, train_step)
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


def setup():
    torch.set_num_threads(2)
    data, endpoints = build()
    attr = endpoints['native'].eval().requires_grad_(False)
    scene = Source(data.name, data.raw, data.grid, data.geom, 3, {}, None, np.arange(len(data.raw)))
    m = OnlineGeometry()
    m.fine.dense_grid = True
    m.center_tail = CenterTail()
    m.vector = VectorDisplacement(m)
    m.eval().requires_grad_(False)
    m.center_lookup = tables(m.fine)
    m.relative_tail = RelativeChannel()
    return m, attr, scene


def test_schedule():
    cfg = SimpleNamespace(seed=42, blocks=32, snr_min=5., snr_max=15., views_per_step=2)
    scenes = [SimpleNamespace(name=n, blocks=2300, record={'train_view_names':['a','b','c']})
              for n in ('truck', 'playroom')]
    tasks = [schedule(scenes, cfg, i, 8) for i in range(16)]
    assert len({s.draw for _, _, s in tasks}) == 16
    for i in (0, 8):
        for j in (0, 1):
            part = tasks[i+j:i+8:2]
            assert [k for _, k, _ in part] == list(LAYOUTS)
            assert all(s.name == scenes[j].name and bool(v.views) == bool(i) for s, _, v in part)


@pytest.mark.parametrize('key', LAYOUTS)
def test_ledger_update_and_replay(key, tmp_path):
    m, attr, scene = setup()
    spec = Visit(scene.name, 0, 3, 915, 518, 10., ('a',))
    part, q = sample(scene, spec, key)
    opt = torch.optim.AdamW(m.relative_tail.parameters(), lr=5.e-4)
    cfg = SimpleNamespace(attribute_batch=2)
    before = m.relative_tail.levels[0].phase[-1].weight.detach().clone()
    row = train_step(m, attr, cfg, scene, spec, key, opt)
    assert not torch.equal(before, m.relative_tail.levels[0].phase[-1].weight)
    assert sum(row['tx_grad']) > 0 and sum(row['rx_grad']) > 0
    fields = AllocationUses(part, q, 3).fields
    assert fields == row['fields']
    assert all(p.grad is None for p in attr.parameters())
    state = tmp_path/'training.jsonl'
    state.write_text('a')
    checkpoint(tmp_path, dict(k=key), m.relative_tail, opt, 1, True)
    state.write_text('ab')
    assert restore(tmp_path, dict(k=key), m.relative_tail, opt) == 1
    assert state.read_text() == 'a'

    def measure(raw):
        return dict(source_psnr=raw.mean().item(), photo_psnr=raw.square().mean().item(), views=[dict(name='a')])

    result = render_pair(m, attr, part, spec, q, 2, fields, measure)
    assert result['uses'] == row['uses']
    assert all(np.isfinite(x) for x in result['delta'].values())
    assert isinstance(m.relative_tail, RelativeChannel)
