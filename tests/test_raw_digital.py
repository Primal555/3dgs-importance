import csv
import zipfile
from dataclasses import asdict

import pytest

from comparison_baselines.digital_link import file_channel_cost, transmit_file
from comparison_baselines.raw_digital import FIXED, LINK, METHODS, SCENES, SEEDS, SNRS, export, validate_link


def test_link_identity_and_failure_accounting(tmp_path):
    assert len(SCENES) == len(set(SCENES)) == 13 and 'train' in SCENES
    assert len(SCENES) * len(METHODS) * len(SNRS) * len(SEEDS) == 2548
    assert len(SCENES) * len(METHODS) * len(FIXED) * len(SEEDS) == 1820
    sender = dict(source_gaussians=2541226, point_count=1575243, payload_sha256='abc',
                  **file_channel_cost(23249202, LINK))
    assert sender['total_channel_uses'] == 70298112
    link = dict(source_sha256='abc', snr_db=8, seed=42, config=asdict(LINK),
                noise_batch_size=32, noiseless=False, status='failed',
                failure_reasons=['crc32_mismatch'], **file_channel_cost(23249202, LINK))
    validate_link(link, sender, 8, 42)
    for key, bad in [('snr_db', 5), ('seed', 43), ('source_sha256', 'xyz'),
                     ('total_channel_uses', 0), ('noiseless', True), ('execution_batch_size', 33)]:
        with pytest.raises(ValueError):
            validate_link({**link, key: bad}, sender, 8, 42)
    row = dict(method='mesongs_c1', snr_db=8, status='failed', metrics=None,
               total_channel_uses=sender['total_channel_uses'])
    ok = dict(row, status='success', metrics={'photo_psnr': 22.8}, snr_db=10)
    status = export(tmp_path, {('truck', 'mesongs_c1'): (sender, [row, ok, dict(row, snr_db=10)])})
    assert status['successes'] == 1 and status['trials'] == 3 and not status['complete_rows']
    with (tmp_path / 'comparison.csv').open() as stream:
        low, high = csv.DictReader(stream)
    assert not low['photo_psnr'] and low['total_channel_uses'] == '70298112'
    assert high['success_rate'] == '0.5' and high['photo_psnr'] == '22.8'


def test_noise_group_must_divide_ldpc_batch(tmp_path):
    source = tmp_path / 'source'
    source.write_bytes(b'abc')
    with pytest.raises(ValueError, match='noise_batch_size'):
        transmit_file(source, tmp_path / 'dest', config=LINK, snr_db=10, seed=42, noise_batch_size=19)
    for noise, batch in ((None, 64), (32, 63), (32, 0), (32, True)):
        with pytest.raises(ValueError):
            transmit_file(source, tmp_path / 'dest', config=LINK, snr_db=10, seed=42,
                          noise_batch_size=noise, execution_batch_size=batch)


def test_execution_batch_keeps_noise_and_partial_tail(tmp_path):
    pytest.importorskip('sionna.phy.fec.ldpc')
    from comparison_baselines.digital_link import LinkConfig

    source = tmp_path / 'source'
    source.write_bytes(bytes(range(251)) * 2)
    config = LinkConfig(k=512, n=768, batch_size=2, device='cpu')
    def send(batch):
        return transmit_file(source, tmp_path / str(batch), config=config, snr_db=12, seed=42,
                             noise_batch_size=2, execution_batch_size=batch)

    first, second = send(None), send(6)
    assert first['codewords'] == 10 and second['execution_batch_size'] == 6
    assert 'execution_batch_size' not in first
    for field in ('config', 'noise_batch_size', 'coded_bit_errors', 'bit_errors', 'crc_error_blocks',
                  'received_sha256', 'status', 'total_channel_uses'):
        assert first[field] == second[field]


def test_fcgs_ply_order_and_geometry(tmp_path):
    pytest.importorskip('plyfile')
    torch = pytest.importorskip('torch')
    from comparison_baselines.fcgs_file import _read_block, _write_block, unpack

    x = torch.arange(5 * 59, dtype=torch.float32).reshape(5, 59)
    ply = _write_block(x[:, :3], x[:, 3:])
    assert list(ply['f_rest_15']) == list(x[:, 7].numpy())
    assert (_read_block(ply) == x.numpy()).all()
    path = tmp_path / 'bins.zip'
    with zipfile.ZipFile(path, 'w') as stream:
        stream.writestr('0.0001/0/mask.b', b'x')
    with pytest.raises(ValueError, match='G-PCC'):
        unpack(path, tmp_path)
    with zipfile.ZipFile(path, 'a') as stream:
        stream.writestr('0.0001/0/xyz_gpcc.bin', b'y')
    assert unpack(path, tmp_path) == ('0.0001', 1)
