from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import relative_experiment as experiment
from gaussian_jscc.online_geometry_training import Visit, write
from gaussian_jscc.relative_channel import RelativeChannel
from gaussian_jscc.relative_optimization import clip_gradients, make_optimizer, set_base_lr
from test_relative_experiment import setup


@pytest.mark.parametrize('limits', [None, [10., 20., 30., 40., 50.]])
def test_grouping_and_gradient_isolation(limits):
    net = RelativeChannel()
    opt = make_optimizer(net, .0005, .1, limits)
    assert [p for g in opt.param_groups for p in g['params']] == list(net.parameters())
    for p in net.parameters():
        p.grad = torch.zeros_like(p)
    a, b = net.levels[:2]
    a.basis.weight.grad[0, 0] = 100.
    a.basis.bias.grad[0] = 2.
    a.calibrate[-1].bias.grad[0] = .5
    b.basis.weight.grad[0, 0] = 15.
    row = {}
    norm = clip_gradients(net, opt, row)
    assert norm.item() == pytest.approx((10000+4+.25+225)**.5)
    assert row['grad_by_level']['frequency'] == [100., 15., 0., 0., 0.]
    assert row['clipped_groups'] == (2 if limits else 1)
    factor = 1. if limits else 1./(norm.item()+1.e-6)
    assert a.basis.weight.grad.norm().item() == pytest.approx(10. if limits else 100.*factor)
    assert a.basis.bias.grad.norm().item() == pytest.approx(1. if limits else 2.*factor)
    assert a.calibrate[-1].bias.grad.norm().item() == pytest.approx(.5*factor)
    assert b.basis.weight.grad.norm().item() == pytest.approx(15.*factor)
    for base in (.0005, .00005):
        set_base_lr(opt, base)
        for group in opt.param_groups:
            multiple = .1 if group['params'][0] is net.levels[group['level']-4].basis.weight else 1.
            assert group['lr'] == pytest.approx(base*multiple)


@pytest.mark.parametrize('limits', [None, [10.]*5])
def test_live_step_and_resume(tmp_path, limits):
    m, attr, scene = setup()
    net = m.relative_tail
    cfg = SimpleNamespace(attribute_batch=2)
    spec = Visit(scene.name, 0, 3, 915, 518, 10., ())
    opt = make_optimizer(net, .0005, .1, limits)
    row = experiment.train_step(m, attr, cfg, scene, spec, 'mixed', opt)
    assert 0 < row['symbol_rms'] <= 2 and len(row['symbol_rms_by_level']) == 5
    assert 0. <= row['symbol_over_noise_fraction'] <= 1.
    assert sum(row['fields'].values()) == row['uses']
    assert row['grad_norm']**2 == pytest.approx(sum(x*x for v in row['grad_by_level'].values() for x in v))
    assert all(p.grad is None for p in attr.parameters())
    experiment.append(tmp_path/'training.jsonl', row)
    plan = dict(frequency_lr_scale=.1, frequency_limits=limits)
    experiment.checkpoint(tmp_path, plan, net, opt, 1, True)
    restarted = make_optimizer(net, .0005, .1, limits)
    assert experiment.restore(tmp_path, plan, net, restarted) == 1
    assert restarted.state_dict()['param_groups'] == opt.state_dict()['param_groups']
    with pytest.raises(ValueError):
        experiment.restore(tmp_path, dict(plan, frequency_lr_scale=1.), net, restarted)


@pytest.mark.parametrize('early', [False, True])
def test_pause_after_validation_then_resume(monkeypatch, tmp_path, early):
    m, attr, scene = setup()
    m.relative_tail = None
    args = SimpleNamespace(steps=2, render_steps=1, stop_after_codec=True, out=tmp_path,
                           resume=False, lr=.0005, render_lr=.00005, frequency_lr_scale=.1,
                           grouped_frequency_limits=[10.]*5, manifest=None, root=None)
    cfg = SimpleNamespace(seed=42)
    events = []
    def simulate(model, attr, config, scene, spec, key, opt, views):
        if opt is not None:
            events.append(('update', opt.param_groups[0]['lr']))
        return dict(loss=1., grad_norm=2., xyz_image_grad=1.)

    def validate(args, model, attr, scenes, config, step, final):
        events.append(('validation', step))
        out = args.out/f'validation_{step:06d}'
        out.mkdir(exist_ok=True)
        write(out/'complete.json', dict(step=step))

    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    monkeypatch.setattr(experiment, 'prepare', lambda *_: (m, attr, dict(truck=1, playroom=2), cfg, None, {}))
    monkeypatch.setattr(experiment, 'experiment_plan', lambda *_: {})
    monkeypatch.setattr(experiment, 'start', lambda *_: None)
    monkeypatch.setattr(experiment, 'report_window', lambda *_: None)
    monkeypatch.setattr(experiment, 'sources', lambda *_: [scene])
    monkeypatch.setattr(type(scene), 'views', lambda *_: ())
    monkeypatch.setattr(experiment, 'visit', lambda *_: SimpleNamespace(snr=10.))
    monkeypatch.setattr(experiment, 'train_step', simulate)
    monkeypatch.setattr(experiment, 'validate_render', validate)
    monkeypatch.setattr(experiment, 'test_locked', lambda *_: events.append(('test', 1)))
    if early:
        args.pause_at = 1
        experiment.run(args)
        assert events == [('update', .00005)] and (tmp_path/'step_000001.pt').is_file()
        assert not (tmp_path/'codec_complete.json').exists()
        args.pause_at, args.resume = None, True
        m.relative_tail = None
    experiment.run(args)
    assert events == [('update', .00005)]*2+[('validation', 2)]
    assert (tmp_path/'codec_complete.json').is_file() and (tmp_path/'step_000002.pt').is_file()
    assert not (tmp_path/'complete.json').exists()
    args.stop_after_codec, args.resume = False, True
    m.relative_tail = None
    experiment.run(args)
    assert events[-3:] == [('update', pytest.approx(.000005)), ('validation', 3), ('test', 1)]
