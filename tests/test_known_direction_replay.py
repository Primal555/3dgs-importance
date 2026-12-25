from dataclasses import make_dataclass
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import known_direction_replay as replay
from gaussian_jscc.known_direction_replay import invert, reconstruct
from gaussian_jscc.paired_receiver import SIGMA, protect


@pytest.mark.parametrize('percent', [5, 12])
def test_inverse_handles_both_caps_interior_and_empty_components(percent):
    p = torch.tensor([0., .003, .25, .97, 1.])
    z = torch.zeros(len(p), 16)
    z[:, 0], z[:, -1] = p.sqrt(), (1-p).sqrt()
    u = torch.eye(16)[None, :, :4].expand(len(p), -1, -1)
    wave, _ = protect(z, u, percent)
    recovered, high, low = invert(wave.sent, u, percent)
    torch.testing.assert_close(recovered, z, atol=1.e-6, rtol=1.e-6)
    torch.testing.assert_close(high.float(), wave.high_inv)
    torch.testing.assert_close(low.float(), wave.low_inv)
    assert float(high[1]) == pytest.approx(.5)
    assert float(low[3]) == pytest.approx(.75**(-.5))
    empty, hi, lo = invert(torch.zeros_like(z), u, percent)
    assert not empty.count_nonzero() and hi.eq(1).all() and lo.eq(1).all()


@pytest.mark.parametrize('percent', [5, 12])
def test_awgn_inverse_only_uses_one_observation_and_subspace(percent):
    rng = torch.Generator().manual_seed(755)
    z = torch.randn(101, 16, generator=rng)
    basis = torch.linalg.qr(torch.randn(101, 16, 4, generator=rng)).Q.contiguous()
    noise = torch.randn(4, *z.shape, generator=rng)*SIGMA
    wave, _ = protect(z, basis, percent)
    result, stats = reconstruct(z, basis, noise, percent, wave, chunk=17)
    assert stats['finite_max_abs'] < 2.e-6
    assert stats['high_inverse_rmse'] > 0
    for i, observation in enumerate(wave.sent+noise):
        x, _, _ = invert(observation, -basis.flip(-1), percent)
        torch.testing.assert_close(result[i+1], x)
        reapplied, _ = protect(x, basis, percent)
        torch.testing.assert_close(reapplied.sent, observation, rtol=2.e-6, atol=2.e-6)


def test_deltas_use_current_packets_even_when_archive_differs(tmp_path, monkeypatch):
    rng = torch.Generator().manual_seed(765)
    z = torch.randn(29, 16, generator=rng)
    u = torch.eye(16)[None, :, :4].expand(len(z), -1, -1)
    noise = torch.randn(4, *z.shape, generator=rng)*SIGMA
    tx = SimpleNamespace(clean=SimpleNamespace(received=z, tiers=torch.ones(len(z))),
                         draw=lambda _, i: SimpleNamespace(received=z+noise[i]))
    rx = make_dataclass('Received', ['power'])(.1)
    spec = dict(attribute_draws=list(range(4)), views=['frame'])
    archive = dict(fields=dict(attributes=8*len(z)), uses=8*len(z))
    ref = dict(**archive, views=spec['views'], draws=spec['attribute_draws'], packet_hash='old',
               references=['source', 'photo'], transfer={str(k): protect(z, u, k)[1] for k in (5, 12)},
               mse={k: [[[.1, .1]]*(1 if k == 'finite' else 4)] for k in ('finite', 'natural', '5', '12')})
    monkeypatch.setattr(replay, 'read', lambda _: ref)
    monkeypatch.setattr(replay, 'packet_digest', lambda *_: 'new')
    monkeypatch.setattr(replay, 'real_views', lambda *_: [(SimpleNamespace(photo_path='frame.jpg'), None, None)])

    def render(_, data, signals, chunk):
        assert len(data.noise) == (4 if data.rx.power else 1)
        errors = {}
        for key, x in signals.items():
            mse = .01 if key == 'natural' or not data.rx.power else (.0001 if key.startswith('ideal_') else .001)
            errors[key] = [[[mse, mse]]*len(x)]
        return errors

    monkeypatch.setattr(replay, 'render_paths', render)
    args = SimpleNamespace(out=tmp_path, paired_run=tmp_path, device='cpu', eval_chunk=32)
    (tmp_path/'truck').mkdir()
    scores = replay.evaluate(args, None, SimpleNamespace(name='truck'), tx, rx, spec, archive, u)
    for row in scores.values():
        assert row['photo']['delta_db'] == pytest.approx(10.)
        assert row['source']['ideal_delta_db'] == pytest.approx(20.)
        assert row['source']['finite_delta_db'] == pytest.approx(0.)
