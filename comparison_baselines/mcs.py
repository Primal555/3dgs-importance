"""基于 TS 38.214 表 5.1.3.1-1 的文件交付配置，信噪比为 Es/N0。"""
from dataclasses import asdict
from pathlib import Path
import json

from .digital_link import LinkConfig, file_channel_cost


SNRS = (0, 3, 5, 8, 10, 12, 15)
TARGETS = (
    120, 157, 193, 251, 308, 379, 449, 526, 602, 679,
    340, 378, 434, 490, 553, 616, 658,
    438, 466, 517, 567, 616, 666, 719, 772, 822, 873, 910, 948,
)
REFERENCE = 'fixed_16qam_v1'
MODES = tuple(f'mcs{i:02d}' for i in range(len(TARGETS))) + (REFERENCE,)
NOISE_BATCH = 32
PROTOCOL = 'raw_3dgs_mcs_v1'
# 仅取首个完整 Truck FCGS 文件的字节数，标定内容和噪声独立生成。
VALIDATE_BYTES = 44_222_939


def mode_config(mode, batch_size=96, device='cuda'):
    """信息长度保持 4096 位，编码长度向上取整到完整复符号。"""
    if mode == REFERENCE:
        return LinkConfig(batch_size=batch_size, device=device)
    index = MODES.index(mode)
    q = 2 if index < 10 else 4 if index < 17 else 6
    denominator = TARGETS[index] * q
    uses = (4096 * 1024 + denominator - 1) // denominator
    return LinkConfig(n=uses * q, bits_per_symbol=q, batch_size=batch_size, device=device)


def describe(mode, batch_size):
    config = mode_config(mode, batch_size)
    return dict(mode=mode, **asdict(config), rate=config.k/config.n,
                target_x1024=None if mode == REFERENCE else TARGETS[MODES.index(mode)],
                constellation=f'{2 ** config.bits_per_symbol}QAM',
                uses_per_word=config.n // config.bits_per_symbol)


def read_policy(path):
    """只接受完整、已校验且与当前代码的调制参数一致的标定结果。"""
    policy = json.loads(Path(path).read_text(encoding='utf-8'))
    if (policy['protocol'] != PROTOCOL or policy['arq'] is not False
            or policy['snr_definition'] != 'Es/N0' or policy['noise_batch_size'] != NOISE_BATCH
            or set(policy['selected']) != set(map(str, SNRS))):
        raise ValueError('标定文件协议或信噪比不匹配')
    links = {}
    for snr in SNRS:
        row = policy['selected'][str(snr)]
        config = mode_config(row['mode'], row['batch_size'])
        if (row['batch_size'] % NOISE_BATCH or row['snr_db'] != snr
                or any(row[key] != value for key, value in describe(row['mode'], row['batch_size']).items())
                or row['validation_codewords'] != file_channel_cost(VALIDATE_BYTES, config)['codewords']
                or row['validation_error_blocks'] != 0):
            raise ValueError(f'{snr} dB 标定数据异常')
        links[snr] = (row['mode'], config)
    return links
