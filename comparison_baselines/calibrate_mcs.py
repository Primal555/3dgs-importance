"""用独立随机文件标定数字基线。每个信噪比统一选档，场景评测单独运行。"""
import argparse
from pathlib import Path
import tempfile

from .digital_link import file_channel_cost, transmit_file
from .mcs import MODES, NOISE_BATCH, PROTOCOL, SNRS, VALIDATE_BYTES, describe, mode_config, read_policy
from .packing import sha256_file
from .raw_digital import write_csv
from .run import _json, _read


SCREEN = 256
QUALIFY = 8192


def _bytes(words):
    return words * 508 - 48


def _seed(stage, snr, mode):
    # 独立于正式场景的种子 42～45。同一轮候选使用同一份输入和独立噪声。
    base = 800_000 + ('screen', 'qualify', 'validate').index(stage) * 100_000 + snr * 1000
    return base, base + MODES.index(mode) + 1


def sample(out, temp, stage, snr, mode, batch):
    import numpy as np
    import torch

    cfg = mode_config(mode, batch)
    size = {'screen': _bytes(SCREEN), 'qualify': _bytes(QUALIFY), 'validate': VALIDATE_BYTES}[stage]
    cost = file_channel_cost(size, cfg)
    payload_seed, noise_seed = _seed(stage, snr, mode)
    path = out / stage / f'snr_{snr}' / f'{mode}.json'
    if path.exists():
        report = _read(path)
    else:
        src = temp / f'{payload_seed}.bin'
        if not src.exists():
            src.write_bytes(np.random.default_rng(payload_seed).bytes(size))
        dst = temp / 'received.bin'
        dst.unlink(missing_ok=True)
        torch.cuda.reset_peak_memory_stats()
        report = transmit_file(src, dst, config=cfg, snr_db=snr, seed=noise_seed,
                               noise_batch_size=NOISE_BATCH)
        if report['status'] == 'success' and sha256_file(dst) != report['source_sha256']:
            raise RuntimeError('接收文件复核失败')
        report.update(stage=stage, mode=mode, payload_seed=payload_seed,
                      peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                      codewords_per_second=cost['codewords'] / report['elapsed_seconds'])
        _json(path, report)
    if (report['config'] != vars(cfg) or report['noise_batch_size'] != NOISE_BATCH
            or report['snr_db'] != snr or report['seed'] != noise_seed or report['noiseless']
            or report['mode'] != mode or report['stage'] != stage or report['payload_seed'] != payload_seed
            or any(report[k] != v for k, v in cost.items())):
        raise ValueError(f'标定记录与设置不匹配，{path}')
    clean = (report['status'] == 'success' and not report['failure_reasons'] and
             not report['crc_error_blocks'] and not report['error_blocks'] and not report['bit_errors']
             and report['source_sha256'] == report['received_sha256'] == report['received_header_sha256'])
    row = dict(stage=stage, snr_db=snr, **describe(mode, batch), passed=clean,
               report=path.relative_to(out).as_posix(), **{key: report[key] for key in (
                   'codewords', 'error_blocks', 'block_error_rate', 'crc_error_blocks', 'ber',
                   'total_channel_uses', 'elapsed_seconds', 'peak_mib', 'codewords_per_second')})
    print(stage, snr, mode, 'errors', row['error_blocks'], '/', row['codewords'],
          'uses', row['uses_per_word'], 'seconds', round(row['elapsed_seconds'], 2), flush=True)
    return row


def ranked(rows):
    return sorted((r for r in rows if r['passed']), key=lambda r: (r['uses_per_word'], r['mode']))


def run(out, batches):
    import torch

    if len(batches) != 3 or any(n <= 0 or n % NOISE_BATCH for n in batches):
        raise ValueError('三种调制的分批数必须为 32 的正整数倍')
    batch = dict(zip((2, 4, 6), batches))
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(protocol=PROTOCOL, snrs=list(SNRS), arq=False, noise_batch_size=NOISE_BATCH,
                snr_definition='Es/N0', screen_words=SCREEN, qualify_words=QUALIFY,
                validation_bytes=VALIDATE_BYTES, gpu=torch.cuda.get_device_name(),
                candidates=[describe(m, batch[mode_config(m).bits_per_symbol]) for m in MODES],
                selection='fewest uses per word passing screen, qualification and independent file check')
    if (out / 'plan.json').exists() and _read(out / 'plan.json') != plan:
        raise ValueError('标定设置发生变化，请使用独立目录')
    _json(out / 'plan.json', plan)
    rows, selected = [], {}
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        def measure(stage, snr, mode):
            row = sample(out, Path(scratch), stage, snr, mode, batch[mode_config(mode).bits_per_symbol])
            rows.append(row)
            return row

        candidates = {}
        for snr in SNRS:
            candidates[snr] = ranked([measure('screen', snr, m) for m in MODES])
            write_csv(out / 'measurements.csv', rows)
        for stage in ('qualify', 'validate'):
            for snr in SNRS:
                while candidates[snr]:
                    best = candidates[snr][0]
                    mode = best['mode']
                    if stage == 'validate' and best['stage'] == 'screen':
                        best = measure('qualify', snr, mode)
                        if not best['passed']:
                            candidates[snr].pop(0)
                            continue
                    result = measure(stage, snr, mode)
                    if not result['passed']:
                        candidates[snr].pop(0)
                        continue
                    candidates[snr][0] = result
                    if stage == 'validate':
                        selected[str(snr)] = dict(snr_db=snr, **describe(mode, result['batch_size']),
                            validation_codewords=result['codewords'], validation_error_blocks=result['error_blocks'],
                            report=result['report'])
                        write_csv(out / 'selected.csv', list(selected.values()))
                    break
                else:
                    raise RuntimeError(f'{snr} dB 没有通过实测的候选配置')
                write_csv(out / 'measurements.csv', rows)
    policy = dict(protocol=PROTOCOL, snr_definition='Es/N0', noise_batch_size=NOISE_BATCH,
                  arq=False, selected=selected, measurements_sha256=sha256_file(out / 'measurements.csv'))
    _json(out / 'policy.json', policy)
    read_policy(out / 'policy.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batches', type=int, nargs=3, required=True, metavar=('QPSK', '16QAM', '64QAM'))
    args = parser.parse_args()
    run(args.out.resolve(), args.batches)
