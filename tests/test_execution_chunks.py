import contextlib

import pytest
import torch

from gaussian_jscc import coordinated_objective, execution_chunks


def test_throughput_selection():
    assert execution_chunks.fastest([(48, 90), (96, 100), (192, 99.5), (384, 82)]) == 192
    assert execution_chunks.fastest([(48, 100), (96, 90), (192, 96)]) == 48
    with pytest.raises(ValueError):
        execution_chunks.profile_chunks('cpu', 'test', None, first=0, total=384, full_batch=True)


def test_full_response_and_retry_preserve_samples(monkeypatch):
    source = coordinated_objective.PackedSamples.__new__(coordinated_objective.PackedSamples)
    source.response_chunk = None
    source.label = 'test'
    source.scale = .001
    rng = torch.Generator().manual_seed(42)
    source.factors = torch.randn(49, 64, 32, generator=rng).half()
    rows = torch.randint(0, 49, (9, 256), generator=rng)
    error = torch.randn(9, 256, 32, generator=rng)
    expected = source.response(rows, error, .05, chunk=2)
    torch.testing.assert_close(source.response(rows, error, .05), expected)
    assert source.response_chunk == 9
    monkeypatch.setattr(coordinated_objective, 'profile_chunks', lambda *a, **k: pytest.fail('重复探测'))
    calls = []
    original = source._response

    def run(idx, err, variance, chunk):
        assert idx is rows and err is error
        calls.append(chunk)
        if chunk > 4:
            raise torch.cuda.OutOfMemoryError()
        return original(idx, err, variance, chunk)

    monkeypatch.setattr(source, '_response', run)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    torch.testing.assert_close(source.response(rows, error, .05), expected)
    torch.testing.assert_close(source.response(rows, error, .05), expected)
    assert calls == [9, 4, 4]


def test_cuda_sweep_and_oom(monkeypatch):
    monkeypatch.setattr(torch.random, 'fork_rng', lambda devices: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: 1024)
    calls = []

    def measure(n):
        calls.append(n)
        if n > 192:
            raise torch.cuda.OutOfMemoryError()

    clock = iter([0., 4., 4., 6., 6., 7.])
    monkeypatch.setattr(execution_chunks.time, 'perf_counter', lambda: next(clock))
    result = execution_chunks.profile_chunks('cuda', 'test', measure, first=48, total=384,
                                             full_batch=True, repeats=1)
    assert calls == [48, 48, 96, 96, 192, 192, 384]
    assert result == 192


def test_cache_sweep_uses_each_draw_once(monkeypatch):
    for key in ('synchronize', 'reset_peak_memory_stats'):
        monkeypatch.setattr(torch.cuda, key, lambda device: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda device: 1024)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda device: 0)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda device: 1024)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (1024*100, 1024*100))
    clock = iter([0., 4., 4., 6., 6., 9.])
    monkeypatch.setattr(execution_chunks.time, 'perf_counter', lambda: next(clock))
    profile = execution_chunks.SceneChunks('cuda', 'test', 64, 900, True)
    sizes = []
    for _ in range(8):
        with profile.measure() as n:
            sizes.append(n)
    assert sizes == [64, 256, 900]+[256]*5
