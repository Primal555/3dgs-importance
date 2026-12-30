"""固定 G2 验证收包条件，交叉组合联合更新前后的完整信道和语义解码器。"""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch


DECODER = 'semantic.semantic_decoder.'
CHANNEL = ('encoders.', 'decoders.', 'wire_repair.', 'attribute_context.')
SCENES = ('truck', 'playroom', 'bonsai')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def publish(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, allow_nan=False, ensure_ascii=False), encoding='utf8')
    tmp.replace(path)


def swap_decoder(channel, decoder):
    if channel.keys() != decoder.keys() or not any(k.startswith(DECODER) for k in channel):
        raise ValueError('两套权重的结构不匹配')
    out = {}
    for k, x in channel.items():
        y = decoder[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(k)
        if not k.startswith((DECODER, *CHANNEL)) and not torch.equal(x, y):
            raise ValueError(f'语义编码器、统计量或其他固定参数发生变化 {k}')
        out[k] = y if k.startswith(DECODER) else x
    return out


def load_joint(pair, step, rt):
    p = pair/'control'/'checkpoints'/f'step_{step:06d}.pt'
    state = torch.load(p, map_location='cpu', weights_only=True)
    plan = state['plan']
    if (state['step'] != step or state['lane'] != 'joint' or plan['role'] != 'control'
            or plan['source_sha256'] != rt.hash or plan['channel'] != rt.source['channel']
            or plan['gradient_ratio'] != 0 or plan['clean_photo_weight'] != 1):
        raise ValueError('要求普通联合组和对应 G2 起点')
    return state, hashlib.sha256(p.read_bytes()).hexdigest()


def paired_rows(a, b):
    if (a['scope'] != 'validation' or b['scope'] != 'validation'
            or a['views'] != b['views'] or not a['views']):
        raise ValueError('验证视角不匹配')
    def index(rows):
        return {(r['layer'], r['path'], r['trial'], r['seed']): r for r in rows}
    x, y = index(a['rows']), index(b['rows'])
    if not x or x.keys() != y.keys() or len(x) != len(a['rows']) or len(y) != len(b['rows']):
        raise ValueError('配对信道条件不同或重复')
    return [(v, y[k]) for k, v in x.items()]


def run(cfg):
    from .cli import seed_all
    from .prefix_feedback_experiment import evaluate_scene, sizes_from
    from .prefix_feedback_runtime import Runtime

    seed_all(42)
    folder = cfg.out/f'step_{cfg.step:06d}'/cfg.arm
    folder.mkdir(exist_ok=True, parents=True)
    rt = Runtime(cfg.pair/'base', cfg.pair/'scenes.json', folder)
    sizes = sizes_from(cfg.pair, rt.hash)
    joint, sha = load_joint(cfg.pair, cfg.step, rt)
    start = {k: v.cpu() for k, v in rt.model.state_dict().items()}
    end = joint['state']
    use_new_channel = cfg.arm == 'c1d0'
    reference, other = (end, start) if use_new_channel else (start, end)
    swapped = swap_decoder(reference, other)
    rt.model.load_state_dict(reference)
    reference_id = rt.model.identity()
    original = cfg.pair/'control'/'evaluation'/(f'step_{cfg.step:06d}' if use_new_channel else 'start')
    record = dict(base=rt.hash, joint=sha, arm=cfg.arm, sizes=sizes, step=cfg.step,
                  validation='fixed XYZ16, fixed scales, matched attribute AWGN', scenes={})
    for name in SCENES:
        rt.model.load_state_dict(start)
        rt.load(name)
        rt.model.load_state_dict(swapped)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_time = time.perf_counter()
        evaluate_scene(rt, name, sizes, 'cross', 'validation')
        torch.cuda.synchronize()
        observed = read(folder/'evaluation'/'cross'/name/'summary.json')
        baseline = read(original/name/'summary.json')
        if baseline['codec_id'] != reference_id:
            raise ValueError('原始收包权重不匹配')
        delta = max(abs(a['diagnostics']['latent_mse']-b['diagnostics']['latent_mse'])
                    for a, b in paired_rows(baseline, observed))
        if delta > 1e-6:
            raise ValueError(f'恢复 latent 与原记录不一致 {delta}')
        result = dict(seconds=time.perf_counter()-start_time, latent_mse_error=delta,
                      peak_mib=torch.cuda.max_memory_allocated()//2**20)
        record['scenes'][name] = result
        print(name, cfg.arm, result, flush=True)
        publish(folder/'progress.json', record)
        del rt.caches[name], rt.scenes[name]
        gc.collect()
    publish(folder/'complete.json', record)


if __name__ == '__main__':
    from .stable_raster import stable_rasterization
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=('c1d0', 'c0d1'), required=True)
    torch.set_num_threads(4)
    with stable_rasterization():
        run(parser.parse_args())
