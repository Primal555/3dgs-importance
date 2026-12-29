import csv
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from comparison_baselines import calibrate_mcs as cal, raw_digital as raw
from comparison_baselines.digital_link import _ldpc_pair, file_channel_cost
from comparison_baselines.mcs import (
    MODES, NOISE_BATCH, REFERENCE, SNRS, TARGETS, VALIDATE_BYTES, describe, mode_config, read_policy,
)


def test_rates_framing_and_seeds():
    assert SNRS == (0, 3, 5, 8, 10, 12, 15)
    assert len(set(MODES)) == 30 and len(TARGETS) == 29
    assert mode_config(REFERENCE) == raw.LINK
    for mode, target in zip(MODES, TARGETS):
        cfg = mode_config(mode)
        assert (cfg.n - cfg.bits_per_symbol) * target < 4096 * 1024 <= cfg.n * target
        cost = file_channel_cost(VALIDATE_BYTES, cfg)
        assert cost['codewords'] == 87054 and cost['payload_bytes_per_codeword'] == 508
        assert cost['total_channel_uses'] == 87054 * (cfg.n // cfg.bits_per_symbol)
    seeds = [cal._seed(stage, snr, mode) for stage in ('screen', 'qualify', 'validate')
             for snr in SNRS for mode in MODES]
    assert len(set(data for data, _ in seeds)) == 21
    assert len(set(noise for _, noise in seeds)) == len(seeds)
    assert not set(raw.SEEDS).intersection(value for seed in seeds for value in seed)


def test_fallback_qualifies_each_candidate_before_validation(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'test')
    calls = []

    def sample(out, temp, stage, snr, mode, batch):
        if snr == 0 and stage != 'screen':
            calls.append((stage, mode))
        fail = snr == 0 and (stage, mode) in [('validate', 'mcs28'), ('qualify', 'mcs27')]
        return dict(stage=stage, snr_db=snr, **describe(mode, batch), passed=not fail,
                    codewords=87054, error_blocks=int(fail), report='sample.json')

    monkeypatch.setattr(cal, 'sample', sample)
    cal.run(tmp_path, [32, 64, 96])
    assert calls == [('qualify', 'mcs28'), ('validate', 'mcs28'), ('qualify', 'mcs27'),
                     ('qualify', 'mcs26'), ('validate', 'mcs26')]
    path = tmp_path / 'policy.json'
    assert read_policy(path)[0][0] == 'mcs26'
    original = path.read_text(encoding='utf-8')
    for field in ('validation_error_blocks', 'validation_codewords', 'n', 'uses_per_word'):
        invalid = json.loads(original)
        invalid['selected']['0'][field] += 1
        path.write_text(json.dumps(invalid), encoding='utf-8')
        with pytest.raises(ValueError):
            read_policy(path)


def test_per_snr_accounting_and_resume(tmp_path, monkeypatch):
    links = read_policy(Path(__file__).resolve().parents[1] / 'configs/raw3dgs_mcs_4090.json')
    assert tuple(links) == SNRS
    sender = dict(source_gaussians=100, point_count=95, payload_sha256='abc', source_bytes=461)
    monkeypatch.setattr(raw, 'payload_for', lambda *args: sender)
    monkeypatch.setattr(raw, 'quality_for', lambda *args: dict(photo_psnr=25., source_psnr=30.))
    calls = []

    batches = {2: 384, 4: 192, 6: 768}

    def deliver(folder, snr, seed, config, *, execution_batch_size):
        calls.append((snr, seed))
        assert config == links[snr][1]
        assert execution_batch_size == batches[config.bits_per_symbol]
        fail = snr == 0 or seed == 43
        return dict(source_sha256='abc', snr_db=snr, seed=seed, config=asdict(config),
                    execution_batch_size=execution_batch_size,
                    noise_batch_size=NOISE_BATCH, noiseless=False, status='failed' if fail else 'success',
                    failure_reasons=['crc32_mismatch'] if fail else [], received_header_sha256='abc',
                    received_sha256=None if fail else 'abc', bit_errors=int(fail), coded_bit_errors=5,
                    crc_error_blocks=int(fail), ber=0., block_error_rate=float(fail)/2,
                    elapsed_seconds=1., peak_mib=1., codewords_per_second=2.,
                    **file_channel_cost(sender['source_bytes'], config))

    monkeypatch.setattr(raw, 'deliver', deliver)
    groups = {}
    for settings in (batches, {}):
        raw.run_method(SimpleNamespace(out=tmp_path, ldpc_batches=settings), groups, {}, 'truck', 'mesongs_c1', links)
    assert len(calls) == len(set(calls)) == 28
    with (tmp_path / 'trials.csv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            assert int(row['execution_batch_size']) == batches[int(row['bits_per_symbol'])]
    with (tmp_path / 'comparison.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7
    for snr, row in zip(SNRS, rows):
        mode, cfg = links[snr]
        assert int(row['snr_db']) == snr and row['mode'] == mode
        assert int(row['total_channel_uses']) == 2 * cfg.n // cfg.bits_per_symbol
        assert float(row['success_rate']) == (0.75 if snr else 0.)
        assert row['photo_psnr'] == ('25.0' if snr else '')
    assert raw.export(tmp_path, groups, links)['planned_trials'] == 2548
    groups['truck', 'mesongs_c1'][1][0]['total_channel_uses'] += 1
    with pytest.raises(ValueError):
        raw.export(tmp_path, groups, links)


def test_low_rates_match_independent_mother_code_windows():
    torch = pytest.importorskip('torch')
    ldpc = pytest.importorskip('sionna.phy.fec.ldpc')
    bits = torch.randint(0, 2, (2, 4096), generator=torch.Generator().manual_seed(94165)).float()
    ref = ldpc.LDPC5GEncoder(4096, 12000, device='cpu')
    windows = ref(bits, rv=[0, 2])
    start = ref.get_start_positions_comp([2])[0]
    buf = torch.cat([windows[:, 0, :start], windows[:, 1, :ref.n_cb_comp-start]], dim=1)
    for mode in ('mcs00', 'mcs01', 'mcs02', 'mcs03', 'mcs04', 'mcs10'):
        cfg = mode_config(mode, device='cpu')
        enc, dec = _ldpc_pair(cfg, torch.device('cpu'))
        selected = buf[:, torch.arange(cfg.n) % buf.shape[1]]
        expected = selected.reshape(2, cfg.bits_per_symbol, -1).transpose(1, 2).flatten(1)
        assert torch.equal(enc(bits), expected)
        assert torch.equal(dec((2 * expected - 1) * 15), bits)
