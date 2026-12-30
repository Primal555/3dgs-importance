import csv
from dataclasses import asdict
from types import SimpleNamespace
import zlib

import pytest

from comparison_baselines import digital_link as link, raw_digital as raw


def test_crc_redo_only_bad_rows_and_keep_failed_originals():
    torch = pytest.importorskip('torch')
    np = pytest.importorskip('numpy')

    def bits(value, valid=True):
        data = bytes([value])
        packed = data + (zlib.crc32(data) ^ int(not valid)).to_bytes(4, 'big')
        return torch.tensor(np.unpackbits(np.frombuffer(packed, dtype=np.uint8))).float()

    data = torch.stack([bits(5), bits(6, False), bits(7, False)])
    llrs = torch.arange(24).reshape(3, 8)
    header = bytearray()

    def decode(selected, num_iter):
        assert torch.equal(selected, llrs[1:]) and num_iter == 60
        return torch.stack([bits(8), bits(9, False)])

    out, failed, remaining = link._decode_crc(data, llrs, decode, 60, header)
    assert failed == [1, 2] and remaining == [2]
    assert list(header) == [5, 6, 7] and out[:, 0].tolist() == [5, 8, 7]
    assert torch.equal(data[1], bits(8)) and torch.equal(data[2], bits(7, False))
    assert link._decode_crc(data, llrs, None, None)[1:] == ([2], [2])


def test_paired_record_reuse_cost_and_replay_checks(tmp_path, monkeypatch):
    sender = dict(source_gaussians=100, point_count=44, payload_sha256='abc', source_bytes=461)
    cost = link.file_channel_cost(461, raw.LINK)
    out = tmp_path / 'receiver_crc60'
    folder = tmp_path / 'results/truck/mesongs_c1'
    reports = folder / 'links/snr_10'
    old = dict(source_sha256='abc', snr_db=10, seed=42, config=asdict(raw.LINK),
               noise_batch_size=32, noiseless=False, status='success', failure_reasons=[],
               received_sha256='abc', received_header_sha256='abc', received_bytes=461,
               bit_errors=0, coded_bit_errors=8, crc_error_blocks=0, error_blocks=0,
               ber=0., block_error_rate=0., elapsed_seconds=1., peak_mib=2.,
               codewords_per_second=2., **cost)
    fail = dict(status='failed', failure_reasons=['crc32_mismatch'], received_sha256=None,
                bit_errors=5, error_blocks=1, crc_error_blocks=1, ber=.001, block_error_rate=.5)
    raw._json(reports / 'trial_0.json', old)
    raw._json(reports / 'trial_1.json', dict(old, seed=43, **fail))
    calls = []

    def deliver(folder, snr, seed, config, *, execution_batch_size, crc_redecode_iterations):
        calls.append(seed)
        result = dict(old, seed=seed, crc_redecode_iterations=crc_redecode_iterations,
                      redecoded_blocks=int(seed != 45))
        if seed != 45:
            result['first_pass'] = fail
        if seed == 44:
            result.update(fail)
        return result

    monkeypatch.setattr(raw, 'deliver', deliver)
    monkeypatch.setattr(raw, 'payload_for', lambda *args: sender)
    monkeypatch.setattr(raw, 'quality_for', lambda *args: dict(photo_psnr=25., source_psnr=31.,
                                                             source_teacher_photo_psnr=26.))
    args = SimpleNamespace(out=tmp_path)
    links = {10: raw.FIXED[10]}
    for _ in range(2):
        groups, paired = {}, {}
        raw.run_method(args, groups, {}, 'truck', 'mesongs_c1', links, (out, paired, 60))
        assert raw.export(tmp_path, groups, links)['successes'] == 2
        assert raw.export(out, paired, links)['successes'] == 3
    assert calls == [43, 44, 45]
    assert raw._read(reports/'trial_1.json')['status'] == 'failed'
    with (out / 'comparison.csv').open() as stream:
        row, = csv.DictReader(stream)
    assert [row[k] for k in ('first_successes', 'redecoded_blocks', 'recovered_blocks')] == ['2', '2', '1']
    assert row['photo_loss_db'] == '1.0' and int(row['total_channel_uses']) == cost['total_channel_uses']
    with (out / 'trials.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert not rows[2]['photo_psnr'] and rows[2]['status'] == 'failed'
    assert all(int(r['total_channel_uses']) == cost['total_channel_uses'] for r in rows)
    raw._json(reports / 'trial_1.json', dict(old, seed=43, coded_bit_errors=9, **fail))
    with pytest.raises(ValueError, match='首次判决'):
        raw.run_method(args, {}, {}, 'truck', 'mesongs_c1', links, (out, {}, 60))


def test_redecode_reuses_noisy_symbols_and_checks_final_hash(tmp_path):
    pytest.importorskip('sionna.phy.fec.ldpc')
    source = tmp_path / 'src'
    source.write_bytes(bytes(range(251)) * 2)
    cfg = link.LinkConfig(k=512, n=768, batch_size=4, decoder_iterations=1, device='cpu')
    for snr in (-12, 6, 20):
        dest = tmp_path / f'recv_{snr}'
        one = link.transmit_file(source, tmp_path / f'first_{snr}', config=cfg, snr_db=snr, seed=75)
        two = link.transmit_file(source, dest, config=cfg, snr_db=snr, seed=75, crc_redecode_iterations=30)
        first = two.get('first_pass', two)
        for key in ('bit_errors', 'status', 'crc_error_blocks', 'received_sha256', 'received_header_sha256'):
            assert one[key] == first[key]
        for key in ('coded_bit_errors', 'total_channel_uses', 'mean_complex_power'):
            assert one[key] == two[key]
        assert two['redecoded_blocks'] == one['crc_error_blocks']
        assert two['crc_error_blocks'] <= two['redecoded_blocks']
        if two['status'] == 'success':
            assert dest.read_bytes() == source.read_bytes()
        else:
            assert not dest.exists()
