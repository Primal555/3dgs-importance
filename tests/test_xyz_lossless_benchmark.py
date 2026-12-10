import numpy as np
import pytest
import torch

from comparison_baselines.xyz_lossless_benchmark import METHODS, decode, encode
from gaussian_jscc.modular_config import ModularCodecConfig
from gaussian_jscc.position_delivery import PositionCostMeter, decode_positions, encode_positions


@pytest.mark.parametrize('method', METHODS)
def test_xyz_lossless_preserves_order_duplicates_and_grid_edges(method):
    xyz = np.array([[65535, 0, 32768], [65535, 0, 32768], [0, 65535, 0],
                    [0, 0, 0], [1, 3, 65535]], dtype=np.int32)
    data = encode(xyz, method)
    np.testing.assert_array_equal(decode(data, len(xyz)), xyz)
    with pytest.raises(ValueError, match='count'):
        decode(data, len(xyz) - 1)
    with pytest.raises(ValueError, match='CRC'):
        decode(data[:-1] + bytes([data[-1] ^ 1]), len(xyz))


@pytest.mark.parametrize('tiers', [[3, 0, 1, 2], [0, 0, 0, 0]])
def test_current_wire_meter_and_archived_codec(tiers):
    xyz = torch.tensor([[0., .3, 1.], [.3, .3, .3], [0., .3, 1.], [.1, .2, .3]])
    q = torch.tensor(tiers)
    current = ModularCodecConfig()
    archived = ModularCodecConfig.from_dict({'position_bits': 16})
    old = encode_positions(xyz, q, archived)
    new = encode_positions(xyz, q, current)
    assert old.startswith(b'GXYZ') and new.startswith(b'XZ16')
    assert PositionCostMeter(current, xyz).stream_bytes(q) == len(new)
    assert torch.equal(decode_positions(new, q, current), decode_positions(old, q, archived))
