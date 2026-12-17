"""验证同包解码只替换 q2 增量，并在失败后恢复接收端状态。"""
from copy import deepcopy

import numpy as np
import pytest
import torch

from gaussian_jscc.budgeted_allocation_evaluation import tier_hash
from gaussian_jscc.context_allocation import assess_layout
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_q2_repair import paired, summarize, verify
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_training import Visit
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


@pytest.fixture
def link():
    torch.set_num_threads(1)
    scene, models = build()
    scene.order = np.random.default_rng(19).permutation(len(scene.raw))
    attr = models['native']
    with torch.no_grad():
        for layer in attr.wire_repair.layers:
            layer.own[-1].bias.fill_(.1)
    model = OnlineGeometry().eval()
    model.vector = VectorDisplacement(model).eval()
    spec = Visit(scene.name, 0, scene.blocks, 0, 52, 10., ('v',))
    return model, attr, scene, spec


def measure(x):
    assert torch.isfinite(x).all()
    values = dict(source_psnr=float(x[:, 3].mean()), photo_psnr=float(x[:, 4].mean()),
                  structure_error=.03, source_mse=.02, photo_mse=.01)
    return dict(**values, views=[dict(name='v', **values)])


@pytest.mark.parametrize('mixed', [True, False])
def test_same_packet_and_only_second_increment_changes(link, mixed):
    model, attr, scene, spec = link
    q = torch.arange(len(scene.raw)) % 4 if mixed else torch.full((len(scene.raw),), 2)
    ref = assess_layout(model, attr, scene, q, 3, spec, 4, measure, CleanPhotoDistortion('mse_ssim', 1/3, 1.))
    calls, records = [], []
    model.register_forward_hook(lambda *_: calls.append(1))
    attr.wire_repair.register_forward_hook(
        lambda w, args, out: records.append((w.disabled_tiers, args[1:5], out.clone())))
    row = paired(model, attr, scene, q, spec, 4, measure)
    assert calls == [1] and [t[0] for t in records] == [(), (2,)]
    for x, y in zip(records[0][1], records[1][1], strict=True):
        assert torch.equal(x, y)
    on, off = (t[2] for t in records)
    assert torch.equal(on[..., :16], off[..., :16])
    assert torch.equal(on[..., 48:], off[..., 48:])
    assert not torch.equal(on[..., 16:48], off[..., 16:48])
    assert torch.equal(records[1][1][0][..., 16:48], off[..., 16:48])
    assert attr.wire_repair.disabled_tiers == ()
    fields = AllocationUses(scene, q, 3).fields
    verify(row, ref, spec, tier_hash(q), fields)
    bad = deepcopy(row)
    bad['scores']['on']['views'][0]['source_psnr'] += .01
    with pytest.raises(ValueError, match='视角'):
        verify(bad, ref, spec, tier_hash(q), fields)
    with pytest.raises(ValueError):
        summarize([row, row])
    row['scores']['off']['photo_psnr'] = row['scores']['on']['photo_psnr'] + .125
    assert summarize([row])['off_minus_on']['photo_psnr']['mean'] == pytest.approx(.125)


def test_restore_on_failure(link):
    model, attr, scene, spec = link
    def fail_off(raw):
        if attr.wire_repair.disabled_tiers:
            raise RuntimeError('render')
        return measure(raw)
    with pytest.raises(RuntimeError, match='render'):
        paired(model, attr, scene, torch.full((len(scene.raw),), 2), spec, 4, fail_off)
    assert attr.wire_repair.disabled_tiers == ()
