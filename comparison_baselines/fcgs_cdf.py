"""沿 FCGS 独立算术编码组分批构造概率表，保留文件内的量化范围和字节边界。"""
import torch


TABLE_BYTES = 2 * 1024 ** 3


def _tables(codec, group, means, scales, weights, step, low, high):
    # 每组由 CUDA 独立编码。一次计算的行数取整到组边界，末组可以不足 group 行。
    width = int(high) - int(low) + 2
    rows = max(1, TABLE_BYTES // (group * width * step.element_size())) * group
    for begin in range(0, len(step), rows):
        end = min(begin + rows, len(step))
        idx = slice(begin, end)
        total = None
        for mean, scale, weight in zip(means, scales, weights):
            part = codec.calculate_cdf(mean[idx], scale[idx], step[idx], low, high)
            # 分开乘、加，保持原始 float32 舍入和混合顺序。
            part.mul_(weight[idx, None])
            if total is None:
                total = part
            else:
                total.add_(part)
            del part
        yield begin, end, total.clamp_(0, 1)
        del total


def encode_mixture(codec, group, symbols, means, scales, weights, step, low, high):
    streams, lengths = [], []
    for begin, end, cdf in _tables(codec, group, means, scales, weights, step, low, high):
        stream, count = codec.arithmetic_encode(symbols[begin:end], cdf, group, *cdf.shape)
        streams.append(stream)
        lengths.append(count)
        del cdf
    if len(streams) == 1:
        return streams[0], lengths[0]
    return torch.cat(streams), torch.cat(lengths)


def decode_mixture(codec, group, stream, counts, means, scales, weights, step, low, high):
    # 文件原有的每组字节数决定解码起点，分批不增加任何报头。
    if len(counts) != (len(step) + group - 1) // group:
        raise ValueError('FCGS 算术编码组数与待解码元素数不符')
    offsets = None
    pieces = []
    for begin, end, cdf in _tables(codec, group, means, scales, weights, step, low, high):
        if begin == 0 and end == len(step):
            return codec.arithmetic_decode(cdf, stream, counts, group, *cdf.shape)
        if offsets is None:
            offsets = [0] + counts.cumsum(0).tolist()
            if offsets[-1] != len(stream):
                raise ValueError('FCGS 算术编码字节数与码流长度不符')
        first, last = begin // group, (end + group - 1) // group
        data = stream[offsets[first]:offsets[last]]
        pieces.append(codec.arithmetic_decode(cdf, data, counts[first:last], group, *cdf.shape))
        del cdf
    return torch.cat(pieces)
