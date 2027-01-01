from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc.context_alternation import select_parameters
from gaussian_jscc.data import to_raw
from gaussian_jscc.heldout_q2_audit import check_reference, effects
from gaussian_jscc.prefix_gradient_audit import backward, compare, layout_seed, logged_rows
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec
from gaussian_jscc.progressive_attribute_experiment import cache_scene, fit_loss_scales
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import activate, content
from test_wire_prefix_repair import forward, pair


@torch.no_grad()
def test_split_q1_prediction_same_wire_and_independent_weights(content):
    base, geom, f, q = content
    old = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split')).eval()
    activate(old)
    old.set_scene_geometry(geom)
    new = LayeredAttributeCodec(base.semantic, replace(old.layer_config, split_q1_prediction=True)).eval()
    new.set_scene_geometry(geom)
    new.load_shared_q1_state(old.state_dict())
    assert 'split_q1_prediction' not in old.layer_config.to_dict()
    assert old.layer_config.receiver_config() == new.layer_config.receiver_config()
    for layout in [q, *(k*(q > 0) for k in (1, 2, 3))]:
        for clean in (False, True):
            a, b = forward(old, f, layout, clean), forward(new, f, layout, clean)
            for x, y in zip(a[:2], b[:2]):
                assert torch.equal(x, y)
            for key in ('transmitted', 'received', 'scales'):
                assert torch.equal(a[2][key], b[2][key])
    ctx = new.attribute_context[0]
    for x, y in zip(ctx.receiver.parameters(), ctx.predictor.parameters(), strict=True):
        assert x.data_ptr() != y.data_ptr()
        y.add_(.1)
    assert torch.equal(forward(old, f, q.clamp_max(1))[0], forward(new, f, q.clamp_max(1))[0])
    assert not torch.equal(forward(old, f, q)[2]['transmitted'], forward(new, f, q)[2]['transmitted'])


@pytest.mark.parametrize('upper', [2,3])
@pytest.mark.parametrize('finite', [True,False])
def test_simulation_only_backprop(content, upper, finite):
    base, geom, f, _ = content
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split'))
    model.set_scene_geometry(geom)
    activate(model)
    batches = [f, f[:1]]
    raw = to_raw(torch.cat(batches).flatten(0,1), geom, model)
    cams = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(geometry=geom, groups=batches,
        group_ids=[torch.arange(a.shape[0]*a.shape[1]).reshape(a.shape[:2]) for a in batches],
        raw=raw, cameras=cams, reference=Reference(raw), degree=3, white_background=False)
    data = cache_scene(model, scene, local_response=True)['training_batches']
    layouts = [(ids>=0).long() for ids in scene.group_ids]
    settings = SimpleNamespace(seed=42, snr=10., attribute_weight=.02, latent_weight=1.,
                               local_response_weight=.1, ssim_weight=1/3, surface_consistency=True)
    rt = SimpleNamespace(model=model, device=f.device, settings=settings, scales=fit_loss_scales([raw]),
                         cal={'1':dict(surface_weight=.1, weight=.04)})
    row = dict(index=0, sparse=False, path='finite_noiseless' if finite else 'awgn',
               noise_seed=42+1000003*55924, source_step=18802)
    select_parameters(model,'q1',1)
    before = model.identity(), torch.get_rng_state()
    args = rt, scene, data, layouts, cams, 2, row
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        main, _, _ = backward(*args, 0)
        high, loss, _ = backward(*args, upper)
        direct, replay, _ = backward(*args, upper, cut=True)
    assert before[0] == model.identity() and torch.equal(before[1],torch.get_rng_state())
    assert loss == replay
    stats = compare(main,high,direct)
    assert stats['receiver']['direct'] == 0 and stats['receiver']['direct_cosine'] is None
    assert stats['receiver']['high'] > 0 and stats['sender']['direct'] > 0
    assert stats['context']['dot'] == pytest.approx(stats['receiver']['dot'] + stats['sender']['dot'])
    assert stats['all']['dot'] == pytest.approx(stats['context']['dot'] + stats['core']['dot'])

    split = LayeredAttributeCodec(base.semantic, replace(model.layer_config, split_q1_prediction=True))
    split.load_shared_q1_state(model.state_dict())
    split.set_scene_geometry(geom)
    select_parameters(split, 'q1', 1)
    rt.model = split
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        low, _, _ = backward(*args, 0)
        higher, new_loss, _ = backward(*args, upper)
        actual, _, _ = backward(*args, upper, cut=True)
    assert loss == new_loss
    after = compare(low, higher, actual)
    assert after['receiver']['high'] == after['predictor']['main'] == after['predictor']['direct'] == 0
    assert after['predictor']['high'] == pytest.approx(stats['receiver']['high'])
    assert after['context']['dot'] == pytest.approx(stats['sender']['dot'])
    for k in main:
        assert torch.equal(low[k], main[k]) and torch.equal(actual[k], direct[k])
        target = k.replace('attribute_context.0.receiver.', 'attribute_context.0.predictor.')
        assert torch.equal(higher[target], high[k])


def test_rotation_and_reference():
    phase = dict(visit_offset=187,source_start=18561)
    row = dict(scene='playroom',phase_step=242,source_step=18803)
    assert layout_seed(row,phase,['truck','playroom','bonsai'],42) == 42+268*1009+1
    with pytest.raises(ValueError):
        layout_seed(dict(row,scene='truck'),phase,['truck','playroom','bonsai'],42)
    e = effects({'00':29., '01':30., '10':32., '11':30.})
    assert e == dict(total=1., channel=1.5, decoder=-.5, interaction=-3.)
    score = dict(source_psnr=28.,photo_psnr=27.,per_view_source_photo=[[28.,27.]])
    docs = [dict(rows=[dict(score,layer=2,path='awgn',trial=1,seed=1043)])]*2
    values = {'00':score, '11':score}
    assert check_reference(docs,values,'awgn',1,1043)['11']['max_view']==0
    with pytest.raises(ValueError):
        check_reference(docs,dict(values, **{'11':dict(score,per_view_source_photo=[[28.,26.]])}),
                        'awgn',1,1043)


def test_log_cutoff(tmp_path):
    log = tmp_path/'loss.jsonl'
    row = dict(scene='truck', source_step=1, phase_step=1, views=['a'], tier_counts=[1,4,0,0],
               path='awgn', layer=1, render_pass=2, spatial_only=True, feedback={'tier':2})
    sample = [dict(row,step=1), dict(row,step=2,path='finite_noiseless'), dict(row,step=3),
              dict(row,step=4,spatial_only=False), dict(row,step=5)]
    log.write_text('\n'.join(map(json.dumps,sample)), encoding='utf-8')
    assert [r['step'] for r in logged_rows(log,4,['truck'])] == [3,2]
