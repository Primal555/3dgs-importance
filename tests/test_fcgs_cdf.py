"""核对 FCGS 分批前后的概率、算术编码组边界和文件内容。"""
from pathlib import Path
import shutil

import pytest

torch = pytest.importorskip('torch')
from comparison_baselines import fcgs_cdf


class Arithmetic:
    """用不同长度的组模拟上游算术编码接口，检查所有分片的输入。"""
    def __init__(self, expected):
        self.expected = expected
        self.offset = 0

    @staticmethod
    def calculate_cdf(mean, scale, step, low, high):
        bins = torch.arange(int(low), int(high) + 2)
        # 逐行计算分段线性 CDF，保持每个输入的计算与 CPU 向量化的尾部长度无关。
        return (0.5 + (step[:, None] * bins - mean[:, None]) * scale[:, None]).clamp(0, 1)

    def check(self, table, group, n, width):
        assert self.offset % group == 0
        assert table.shape == (n, width)
        assert torch.equal(table, self.expected[self.offset:self.offset+n])
        self.offset += n

    def arithmetic_encode(self, symbols, cdf, group, n, width):
        self.check(cdf, group, n, width)
        packets = []
        for values in symbols.split(group):
            padding = torch.zeros(int(values[0]) % 3, dtype=torch.uint8)
            packets.append(torch.cat([values.byte(), padding]))
        return torch.cat(packets), torch.tensor([len(p) for p in packets], dtype=torch.int32)

    def arithmetic_decode(self, cdf, stream, counts, group, n, width):
        self.check(cdf, group, n, width)
        packets = stream.split(counts.tolist())
        return torch.cat([p[:min(group, n - i*group)] for i, p in enumerate(packets)]).short()


@pytest.mark.parametrize('groups_per_tile', [1, 3, 10])
def test_wire_equivalence_and_partial_last_group(monkeypatch, groups_per_tile):
    n, group, width = 53, 8, 17
    rng = torch.Generator().manual_seed(120)
    step = torch.rand(n, generator=rng)
    means = torch.rand(3, n, generator=rng)
    scales = torch.rand(3, n, generator=rng) + 0.1
    weights = torch.randn(3, n, generator=rng).softmax(0)
    symbols = torch.arange(n).short() % (width - 1)
    args = means, scales, weights, step, -8, 7
    expected = sum(Arithmetic.calculate_cdf(m, s, step, -8, 7) * w[:, None]
                   for m, s, w in zip(means, scales, weights)).clamp(0, 1)
    payload, counts = Arithmetic(expected).arithmetic_encode(symbols, expected, group, n, width)
    monkeypatch.setattr(fcgs_cdf, 'TABLE_BYTES', group * width * 4 * groups_per_tile)
    actual, sizes = fcgs_cdf.encode_mixture(Arithmetic(expected), group, symbols, *args)
    assert torch.equal(actual, payload) and torch.equal(sizes, counts)
    decoded = fcgs_cdf.decode_mixture(Arithmetic(expected), group, payload, counts, *args)
    assert torch.equal(decoded, symbols)
    with pytest.raises(ValueError):
        fcgs_cdf.decode_mixture(Arithmetic(expected), group, payload, counts[1:], *args)


def test_private_fcgs_copy(tmp_path):
    pytest.importorskip('plyfile')
    from comparison_baselines.fcgs_file import _prepare_model
    repo = Path(__file__).resolve().parents[1] / 'external/attribute_codecs/FCGS'
    if not (repo / 'model/FCGS_model.py').is_file() or not shutil.which('git'):
        pytest.skip('需要已安装的官方 FCGS 代码和 Git')
    before = {name: (repo / 'model' / name).read_bytes() for name in ('FCGS_model.py', 'encodings_cuda.py')}
    _prepare_model(repo, tmp_path)
    for name, original in before.items():
        assert (repo / 'model' / name).read_bytes() == original
        modified = (tmp_path / 'model' / name).read_bytes()
        assert modified != original
        compile(modified, name, 'exec')
