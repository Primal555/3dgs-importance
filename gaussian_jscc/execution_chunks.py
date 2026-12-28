"""用当前设备上的实际工作量选择执行分片，保持每次参数更新的样本数。"""
from contextlib import contextmanager
from statistics import median
import time

import torch


def fastest(samples):
    """计时接近时优先减少分片，避免把微小的计时抖动当作收益。"""
    peak = max(rate for _, rate in samples)
    return max(size for size, rate in samples if rate >= .99*peak)


def _next_size(device, size, total):
    """根据刚完成的计算实际使用的工作区估算下一档，同时给场景内波动留余量。"""
    allocated = torch.cuda.memory_allocated(device)
    demand = torch.cuda.max_memory_allocated(device)-allocated
    free = torch.cuda.mem_get_info(device.index)[0]+torch.cuda.memory_reserved(device)-allocated
    limit = int(.85*free*size/max(1, demand))
    return min(total, size*4, limit) if limit > size*1.1 else size


class SceneChunks:
    """用缓存构建时本来就有的各轮收包分次计时。每轮遍历全场景且只累加一次。"""

    def __init__(self, device, name, first, total, enabled):
        self.device = torch.device(device)
        self.name = name
        self.size = min(first, total)
        self.total = total
        self.measuring = enabled and self.device.type == 'cuda'
        self.results = []

    @contextmanager
    def measure(self):
        if not self.measuring:
            yield self.size
            return
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        yield self.size
        torch.cuda.synchronize(self.device)
        rate = self.total/(time.perf_counter()-start)
        self.results.append((self.size, rate))
        nxt = _next_size(self.device, self.size, self.total)
        print(self.name, 'chunk', self.size, 'blocks/s', round(rate, 1),
              'peak MiB', torch.cuda.max_memory_allocated(self.device)//2**20, flush=True)
        if nxt == self.size:
            self.size = fastest(self.results)
            self.measuring = False
            print(self.name, 'selected', self.size, flush=True)
        else:
            self.size = nxt


def profile_chunks(device, name, run, *, first, total, full_batch, repeats=3):
    """run 只处理已固定的数据。整批模式每次执行 total 块，单片模式执行候选块数。"""
    if min(first, total, repeats) < 1:
        raise ValueError('分片、总量和测量次数必须为正')
    device = torch.device(device)
    size = min(first, total)
    if device.type != 'cuda':
        return total if full_batch else size
    results = []
    peak_bytes = 0
    with torch.random.fork_rng(devices=[device]):
        while True:
            if not full_batch:
                # 缓存准备与评估进程中，纯解码的峰值不能用来估算下一次反向求导。
                # 训练进程始终按整批计时，保留其跨步峰值。
                torch.cuda.reset_peak_memory_stats(device)
            try:
                # 预热后计时，计入 CPU 缓存搬运、显存展开和所有分片的同步开销。
                if full_batch or not results:
                    run(size)
                torch.cuda.synchronize(device)
                elapsed = []
                for _ in range(repeats):
                    start = time.perf_counter()
                    run(size)
                    torch.cuda.synchronize(device)
                    elapsed.append(time.perf_counter()-start)
                rate = (total if full_batch else size)/median(elapsed)
                results.append((size, rate))
                peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
            except torch.cuda.OutOfMemoryError:
                if size == 1 and not results:
                    raise
                print(name, 'OOM at', size, 'blocks', flush=True)
            if not results or results[-1][0] != size:
                torch.cuda.empty_cache()
                if results:
                    break
                size = max(1, size//2)
                continue
            if size == total:
                break
            nxt = min(total, size*2) if full_batch else _next_size(device, size, total)
            if nxt == size:
                break
            size = nxt
    selected = fastest(results)
    print(name, 'blocks/s', {n: round(v, 1) for n, v in results}, 'selected', selected,
          'peak MiB', peak_bytes//2**20, flush=True)
    return selected
