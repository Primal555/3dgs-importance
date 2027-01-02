"""13 个原始 3DGS 场景的数字交付。按档位缓存实际码流，按噪声试验断点续跑。"""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from .digital_link import LinkConfig, file_channel_cost, transmit_file
from .mcs import NOISE_BATCH, REFERENCE, SNRS, describe, read_policy
from .packing import sha256_file
from .run import ROOT, _dataset_identity, _json, _read, _subprocess_environment, summarize_trials


SCENES = ('truck', 'train', 'playroom', 'drjohnson', 'bonsai', 'garden', 'counter',
          'kitchen', 'room', 'stump', 'bicycle', 'flowers', 'treehill')
METHODS = ('fcgs_0.0001', 'fcgs_0.0002', 'fcgs_0.0004', 'fcgs_0.0008', 'fcgs_0.0016',
           'mesongs_c1', 'mesongs_c3')
SEEDS = (42, 43, 44, 45)
LINK = LinkConfig(batch_size=96)
FIXED = {snr: (REFERENCE, LINK) for snr in (10, 5, 8, 12, 15)}


def source_dir(root, scene):
    if scene in ('truck', 'train'):
        return root / 'data/tandt_db/tandt' / scene
    if scene in ('playroom', 'drjohnson'):
        return root / 'data/tandt_db/db' / scene
    return root / 'data/mipnerf360' / scene


def plan_for(root, camera_plan, train_scene, links=FIXED, *, names=SCENES):
    records = _read(camera_plan)['scene_records']
    records['train'] = _read(train_scene)
    scenes = {}
    for name in names:
        rec = records[name]
        names = rec['test_view_names']
        if (not names or len(set(names)) != len(names) or rec['resolution'] != 2
                or rec['images'] != 'images' or rec['white_background']):
            raise ValueError(f'{name} 的相机记录不符合主线评测设置')
        source = source_dir(root, name)
        ply = root / 'data/pretrained_3dgs' / name / 'point_cloud/iteration_30000/point_cloud.ply'
        if not (source / 'images').is_dir() or not (source / 'sparse').is_dir() or not ply.is_file():
            raise FileNotFoundError(f'{source} 或 {ply}')
        scenes[name] = dict(source=str(source), ply=str(ply), camera_names=names,
                            source_bytes=ply.stat().st_size, source_mtime_ns=ply.stat().st_mtime_ns)
    link = (asdict(LINK) if links == FIXED else
            {str(snr): describe(mode, cfg.batch_size) for snr, (mode, cfg) in links.items()})
    return dict(scenes=scenes, methods=list(METHODS), snrs=sorted(links), seeds=list(SEEDS),
                resolution=2, images='images', white_background=False, camera_split='test',
                link=link, noise_batch_size=NOISE_BATCH, arq=False, pretrained_weights='shared',
                snr_definition='Es/N0', cost_unit='complex channel uses per delivery',
                quality_conditioning='successful_file_delivery', mesongs_iterations=0,
                camera_plan=str(camera_plan), train_scene=str(train_scene))


def vertex_count(ply):
    with ply.open('rb') as stream:
        for line in stream:
            if line.startswith(b'element vertex '):
                points = int(line.split()[-1])
                if points > 0:
                    return points
                break
            if line.strip() == b'end_header':
                break
    raise ValueError(f'PLY 缺少有效点数 {ply}')


def matched_plan(args, links):
    """复用分配器的剪枝输入和测试视角。CBR 分母始终取剪枝前的原始高斯数量。"""
    archive = _read(args.matched_run / 'plan.json')
    names = archive['train']
    if not names or len(set(names)) != len(names) or not set(names) <= set(SCENES):
        raise ValueError('分配器的场景名单无效')
    plan = plan_for(args.root, args.camera_plan, args.train_scene, links, names=names)
    methods = [m for m in METHODS if m.startswith(args.matched_method + '_')]
    if not methods or 10 not in links:
        raise ValueError('缺少指定的数字基线或 10 dB 配置')
    plan.update(methods=methods, matched_run=str(args.matched_run),
                cbr_definition='total_channel_uses / (59 * original_gaussians)')
    for name, rec in plan['scenes'].items():
        original = Path(rec['ply'])
        entry = archive['entries'][name]
        source, ply = (args.matched_root / entry[k] for k in ('source', 'ply'))
        observed = _read(args.matched_run / 'test' / name / 'q2' / '0.json')
        if (entry['name'] != name or [v['name'] for v in observed['received']['views']] != rec['camera_names']
                or not (source / 'images').is_dir() or not (source / 'sparse').is_dir()):
            raise ValueError(f'{name} 的测试相机或输入目录与分配器不符')
        n = vertex_count(original)
        if vertex_count(ply) >= n or sha256_file(ply) != archive['ply'][name]:
            raise ValueError(f'{name} 剪枝点云与分配器不符')
        rec.update(source=str(source), ply=str(ply), matched_sha256=archive['ply'][name],
                   source_bytes=ply.stat().st_size, source_mtime_ns=ply.stat().st_mtime_ns,
                   original_gaussians=n, original_ply_sha256=sha256_file(original))
    return plan


def prepare_scene(folder, record):
    path = folder / 'input.json'
    if path.exists():
        existing = _read(path)
        if any(existing[k] != v for k, v in record.items()):
            raise ValueError(f'场景记录变化，{folder}')
        return existing
    ply = Path(record['ply'])
    points = vertex_count(ply)
    result = dict(record, source_sha256=sha256_file(ply), source_gaussians=points,
                  dataset_sha256=_dataset_identity(Path(record['source']), 'images'))
    _json(folder / 'cameras.json', record['camera_names'])
    _json(path, result)
    return result


def worker(args, env_name, module, flags, log):
    import torch

    # 子进程独占当前执行阶段，归还 LDPC 在父进程中缓存的显存。
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    python = args.envs / env_name / 'bin/python'
    env = _subprocess_environment(python)
    env.pop('PYTHONPATH', None)
    if env_name == 'maskgs' and args.eval_path:
        env['PYTHONPATH'] = args.eval_path
    command = [str(python), '-u', '-m', 'comparison_baselines.' + module, *map(str, flags)]
    start = time.monotonic()
    with log.open('a', encoding='utf-8') as stream:
        print(command, file=stream, flush=True)
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print('elapsed_seconds', time.monotonic() - start, file=stream)


def codec_parameters(args, method):
    if method.startswith('fcgs_'):
        return 'gs_fcgs', 'fcgs_file', args.root / 'external/attribute_codecs/FCGS'
    return 'gs_mesongs', 'mesongs_adapter', args.root / 'comparison_baselines/MesonGS'


def payload_for(args, folder, method, scene, links=FIXED):
    encoded = folder / 'encoded'
    payload = encoded / 'bins.zip'
    config = method.split('_')[1]
    if not (encoded / 'encode.json').exists():
        if (folder / 'sender.json').exists() or (folder / 'links').exists():
            raise ValueError(f'已有交付记录，缺少编码记录，{folder}')
        flags = ['encode', '--ply', scene['ply'], '--out', encoded]
        if method.startswith('fcgs_'):
            flags.extend(['--rate', config])
        else:
            flags.extend(['--config', config, '--source', scene['source'], '--resolution', 2,
                          '--images', 'images', '--iterations', 0, '--device', 'cuda'])
        env, module, repo = codec_parameters(args, method)
        worker(args, env, module, [*flags, '--repo', repo], folder / 'sender.log')
    meta = _read(encoded / 'encode.json')
    if (meta['input_sha256'] != scene['source_sha256'] or meta['config'] != config
            or meta['input_point_count'] != scene['source_gaussians']
            or meta['archive_bytes'] != payload.stat().st_size):
        raise ValueError(f'输入或压缩档位不一致，{encoded}')
    if method.startswith('mesongs_') and (meta['iterations'] or meta['resolution'] != 2
            or meta['images'] != 'images' or meta['white_background'] or meta['source'] != scene['source']):
        raise ValueError(f'MesonGS 相机或优化设置不一致，{encoded}')
    size = payload.stat().st_size
    sender = dict(method=method, payload_sha256=sha256_file(payload), input_sha256=meta['input_sha256'],
                  point_count=meta['point_count'], source_gaussians=meta['input_point_count'], source_bytes=size)
    if links == FIXED:
        sender.update(file_channel_cost(size, LINK))
    else:
        sender['cost_by_snr'] = {str(s): dict(mode=mode, **file_channel_cost(size, cfg))
                                 for s, (mode, cfg) in links.items()}
    path = folder / 'sender.json'
    if path.exists() and _read(path) != sender:
        raise ValueError(f'已保存的码流发生变化，{folder}')
    _json(path, sender)
    return sender


def quality_for(args, folder, scene, sender):
    path = folder / 'evaluation/metrics.json'
    received = folder / 'received.zip'
    ply = folder / 'received.ply'
    if not path.exists():
        if sha256_file(received) != sender['payload_sha256']:
            raise ValueError(f'收到的文件哈希不符，{received}')
        env, module, repo = codec_parameters(args, sender['method'])
        worker(args, env, module, ['decode', '--archive', received, '--ply', ply, '--repo', repo],
               folder / 'receiver.log')
        worker(args, 'maskgs', 'evaluate', [
            '--source', scene['source'], '--source-ply', scene['ply'], '--received-ply', ply,
            '--out', path.parent, '--resolution', 2, '--images', 'images', '--device', 'cuda',
            '--camera-names-json', folder.parent / 'cameras.json', '--views', len(scene['camera_names']),
            '--image-views', 2], folder / 'receiver.log')
    data = _read(path)
    ident = data['identity']
    if (ident['source_ply']['sha256'] != scene['source_sha256']
            or ident['camera_names'] != scene['camera_names'] or ident['resolution'] != 2
            or ident['images'] != 'images' or ident['white_background'] or ident['camera_split'] != 'test'
            or ident['received_ply']['count'] != sender['point_count']):
        raise ValueError(f'评估视角、源场景或点数不一致，{path}')
    receipt = folder / 'quality.json'
    quality = dict(payload_sha256=sender['payload_sha256'], metrics=data['metrics'],
                   evaluation_sha256=sha256_file(path), decoded_ply_sha256=ident['received_ply']['sha256'])
    if receipt.exists():
        if _read(receipt) != quality:
            raise ValueError(f'评估记录变化，{receipt}')
    else:
        if sha256_file(ply) != quality['decoded_ply_sha256'] or sha256_file(received) != sender['payload_sha256']:
            raise ValueError(f'接收文件与评估记录不一致，{path}')
        _json(receipt, quality)
    ply.unlink(missing_ok=True)
    return quality['metrics']


def validate_link(link, sender, snr, seed, config=LINK):
    batch = link.get('execution_batch_size', config.batch_size)
    if type(batch) is not int or batch < 1 or batch % NOISE_BATCH:
        raise ValueError('LDPC 执行批量与固定噪声分组不匹配')
    if (link['source_sha256'] != sender['payload_sha256'] or link['snr_db'] != snr or link['seed'] != seed
            or link['config'] != asdict(config) or link['noise_batch_size'] != NOISE_BATCH or link['noiseless']
            or any(link[k] != v for k, v in file_channel_cost(sender['source_bytes'], config).items())):
        raise ValueError('数字交付的码流、种子或计费参数与计划不符')
    if link['status'] == 'success':
        if (link['crc_error_blocks'] or link['failure_reasons'] or link['bit_errors']
                or link['received_sha256'] != sender['payload_sha256']
                or link['received_header_sha256'] != sender['payload_sha256']):
            raise ValueError('成功记录未通过完整性复核')
    elif link['status'] != 'failed' or not link['failure_reasons']:
        raise ValueError('无效的数字交付状态')


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix('.csv.tmp')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def export(out, groups, links=FIXED):
    trials, summary = [], []
    for (name, method), (sender, items) in groups.items():
        if not items:
            continue
        common = dict(scene=name, method=method, source_gaussians=sender['source_gaussians'],
                      received_gaussians=sender['point_count'], payload_bytes=sender['source_bytes'],
                      payload_sha256=sender['payload_sha256'], **sender.get('evaluation_key', {}))
        by_snr = {}
        for item in items:
            snr = item['snr_db']
            if snr not in by_snr:
                mode, cfg = links[snr]
                cost = file_channel_cost(sender['source_bytes'], cfg)
                by_snr[snr] = dict(mode=mode, k=cfg.k, n=cfg.n, bits_per_symbol=cfg.bits_per_symbol,
                                   rate=cfg.k/cfg.n, codewords=cost['codewords'],
                                   total_channel_uses=cost['total_channel_uses'])
                if 'original_gaussians' in common:
                    by_snr[snr]['cbr'] = cost['total_channel_uses'] / (59 * common['original_gaussians'])
            if by_snr[snr]['total_channel_uses'] != item['total_channel_uses']:
                raise ValueError(f'{name} {method} {snr} dB 实发成本与文件账本不一致')
            row = {**common, **by_snr[snr], **item}
            row.update(row.pop('metrics') or {})
            trials.append(row)
        for group in sorted(summarize_trials(items), key=lambda x: x['snr_db']):
            rows = [r for r in items if r['snr_db'] == group['snr_db']]
            paired = {}
            if 'first_status' in rows[0]:
                paired = dict(first_successes=sum(r['first_status'] == 'success' for r in rows),
                              redecoded_blocks=sum(r['redecoded_blocks'] for r in rows),
                              recovered_blocks=sum(r['redecoded_blocks']-r['crc_error_blocks'] for r in rows),
                              crc_redecode_iterations=rows[0]['crc_redecode_iterations'])
            metrics = group['metrics'] or {}
            if 'source_teacher_photo_psnr' in metrics:
                paired['photo_loss_db'] = metrics['source_teacher_photo_psnr'] - metrics['photo_psnr']
            summary.append(dict(**common, **by_snr[group['snr_db']], snr_db=group['snr_db'], trials=group['trials'],
                                successes=group['successes'], success_rate=group['success_rate'],
                                complete=group['trials'] == len(SEEDS),
                                quality_conditioning=group['quality_conditioning'],
                                **paired, **metrics))
    write_csv(out / 'trials.csv', trials)
    write_csv(out / 'comparison.csv', summary)
    plan = _read(out / 'plan.json') if (out / 'plan.json').exists() else {}
    jobs = len(plan.get('scenes', SCENES)) * len(plan.get('methods', METHODS))
    status = dict(trials=len(trials), planned_trials=jobs*len(links)*len(SEEDS),
                  complete_rows=sum(r['complete'] for r in summary), payloads=len(groups),
                  successes=sum(r['status'] == 'success' for r in trials))
    if trials and 'first_status' in trials[0]:
        status.update(first_successes=sum(r['first_status'] == 'success' for r in trials),
                      redecoded_blocks=sum(r['redecoded_blocks'] for r in trials),
                      recovered_blocks=sum(r['redecoded_blocks']-r['crc_error_blocks'] for r in trials))
    _json(out / 'progress.json', status)
    return status


def deliver(folder, snr, seed, config, *, execution_batch_size=None, crc_redecode_iterations=None):
    import torch

    dst = folder / ('received.zip' if not (folder / 'received.zip').exists() else 'check.zip')
    torch.cuda.reset_peak_memory_stats()
    link = transmit_file(folder / 'encoded/bins.zip', dst, config=config, snr_db=snr,
                         seed=seed, noise_batch_size=NOISE_BATCH, execution_batch_size=execution_batch_size,
                         crc_redecode_iterations=crc_redecode_iterations)
    link.update(peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                codewords_per_second=link['codewords'] / link['elapsed_seconds'])
    if dst.name == 'check.zip':
        dst.unlink(missing_ok=True)
    return link


def paired_delivery(folder, original, revised, sender, snr, seed, config, batch, iterations):
    """新帧只发一次。历史失败帧按原始种子重建软信息，首次判决必须与原记录一致。"""
    first = _read(original) if original.exists() else None
    if first is not None:
        validate_link(first, sender, snr, seed, config)
    if revised.exists():
        final = _read(revised)
    elif first is not None and not first['crc_error_blocks']:
        final = dict(first, crc_redecode_iterations=iterations, redecoded_blocks=0)
    else:
        final = deliver(folder, snr, seed, config, execution_batch_size=batch,
                        crc_redecode_iterations=iterations)
    validate_link(final, sender, snr, seed, config)
    prior = dict(final)
    prior.update(prior.pop('first_pass', {}))
    count = prior.pop('redecoded_blocks')
    if (prior.pop('crc_redecode_iterations') != iterations or count != prior['crc_error_blocks']
            or not 0 <= final['crc_error_blocks'] <= count):
        raise ValueError(f'CRC 复核参数与首轮不一致，{revised}')
    validate_link(prior, sender, snr, seed, config)
    if first is not None:
        keys = ('status', 'failure_reasons', 'bit_errors', 'coded_bit_errors', 'crc_error_blocks',
                'error_blocks', 'received_sha256', 'received_header_sha256', 'received_bytes',
                'scrambler', 'noise_variance')
        if any(prior.get(k) != first.get(k) for k in keys):
            raise ValueError(f'首次判决或信道观测与历史记录不一致，{original}')
    else:
        first = prior
        _json(original, first)
    if not revised.exists():
        _json(revised, final)
    return first, final


def trial_row(link, report, out, method, snr, i, config, metrics):
    ok = link['status'] == 'success'
    return dict(method=method, snr_db=snr, trial=i, seed=SEEDS[i], status=link['status'],
                execution_batch_size=link.get('execution_batch_size', config.batch_size),
                metrics=metrics if ok else None, total_channel_uses=link['total_channel_uses'],
                link_report=report.relative_to(out).as_posix(),
                failure_reasons='|'.join(link['failure_reasons']),
                **{k: link[k] for k in ('received_sha256', 'bit_errors', 'coded_bit_errors',
                    'crc_error_blocks', 'ber', 'block_error_rate', 'elapsed_seconds',
                    'peak_mib', 'codewords_per_second')})


def run_method(args, groups, scene, name, method, links, paired=None, *, first_snr=None):
    folder = args.out / 'results' / name / method
    folder.mkdir(parents=True, exist_ok=True)
    sender = payload_for(args, folder, method, scene, links)
    if 'camera_names' in scene:
        names = json.dumps(scene['camera_names'], separators=(',', ':'), ensure_ascii=False).encode()
        sender = dict(sender, evaluation_key=dict(source_ply_sha256=scene['source_sha256'], camera_split='test',
                      test_views=len(scene['camera_names']), camera_names_sha256=hashlib.sha256(names).hexdigest(),
                      resolution=2))
        if 'original_gaussians' in scene:
            sender['evaluation_key'].update(original_gaussians=scene['original_gaussians'],
                                            original_ply_sha256=scene['original_ply_sha256'])
    items = []
    groups[name, method] = (sender, items)
    if paired is not None:
        revised_out, revised_groups, iterations = paired
        revised_items = []
        revised_groups[name, method] = (sender, revised_items)
    metrics = None
    for snr, (mode, config) in links.items():
        if first_snr is not None and snr != first_snr:
            continue
        batch = getattr(args, 'ldpc_batches', {}).get(config.bits_per_symbol)
        for i, seed in enumerate(SEEDS):
            report = folder / 'links' / f'snr_{snr}' / f'trial_{i}.json'
            fresh = not report.exists()
            if paired is not None:
                revised = revised_out / report.relative_to(args.out)
                pending = not revised.exists()
                link, final = paired_delivery(folder, report, revised, sender, snr, seed, config,
                                              batch, iterations)
            elif fresh:
                link = deliver(folder, snr, seed, config, execution_batch_size=batch)
                validate_link(link, sender, snr, seed, config)
                _json(report, link)
            else:
                link = _read(report)
                validate_link(link, sender, snr, seed, config)
            ok = (final if paired is not None else link)['status'] == 'success'
            if ok and metrics is None:
                metrics = quality_for(args, folder, scene, sender)
                print(name, method, 'photo_psnr', metrics['photo_psnr'], 'source_psnr', metrics['source_psnr'])
            items.append(trial_row(link, report, args.out, method, snr, i, config, metrics))
            if paired is not None:
                row = trial_row(final, revised, revised_out, method, snr, i, config, metrics)
                row.update(first_status=link['status'], redecoded_blocks=final['redecoded_blocks'],
                           crc_redecode_iterations=iterations)
                revised_items.append(row)
                if pending and (fresh or final['redecoded_blocks']):
                    print('CRC', name, method, snr, i, link['status'], '->', final['status'],
                          'blocks', final['redecoded_blocks'], 'remaining', final['crc_error_blocks'],
                          'seconds', round(final['elapsed_seconds'], 2), flush=True)
                    export(revised_out, revised_groups, links)
            if fresh:
                print(name, method, snr, mode, i, link['status'], link['total_channel_uses'],
                      round(link['elapsed_seconds'], 2), flush=True)
                export(args.out, groups, links)
    (folder / 'received.zip').unlink(missing_ok=True)
    if paired is not None:
        export(revised_out, revised_groups, links)
    else:
        export(args.out, groups, links)
    (folder / 'error.json').unlink(missing_ok=True)


def run(args):
    links = read_policy(args.mcs_policy) if args.mcs_policy else FIXED
    matched = getattr(args, 'matched_run', None) is not None
    plan = matched_plan(args, links) if matched else plan_for(args.root, args.camera_plan, args.train_scene, links)
    if args.mcs_policy:
        plan['policy_sha256'] = sha256_file(args.mcs_policy)
    path = args.out / 'plan.json'
    if path.exists() and plan != _read(path):
        raise ValueError('批次参数或输入已变，请核对输出目录')
    _json(path, plan)
    groups = {}
    paired = None
    iterations = getattr(args, 'crc_redecode_iterations', None)
    if iterations is not None:
        if iterations <= max(cfg.decoder_iterations for _, cfg in links.values()):
            raise ValueError('CRC 复核译码轮数必须大于首次译码轮数')
        revised = args.out / f'receiver_crc{iterations}'
        policy = dict(plan, crc_redecode_iterations=iterations, parent_plan_sha256=sha256_file(path),
                      receiver='CRC failed words only, same LLR, fresh decoding from iteration 1')
        if (revised / 'plan.json').exists() and _read(revised / 'plan.json') != policy:
            raise ValueError('接收复核计划变化')
        _json(revised / 'plan.json', policy)
        paired = (revised, {}, iterations)
    pending = [(name, method) for name in plan['scenes'] for method in plan['methods']]
    # 先核对已经产生的结果，再续跑尚未完成的档位。
    pending.sort(key=lambda pair: -len(list(
        (args.out / 'results' / pair[0] / pair[1] / 'links').glob('snr_*/trial_*.json'))))
    # 先完成全部剪枝码流的 10 dB 交付，再复用码流和已校验的试次补齐其余 SNR。
    if matched:
        links = {10: links[10], **links}
        for name, method in pending:
            folder = args.out / 'results' / name / method
            print(time.strftime('%F %T'), '10 dB', name, method, flush=True)
            scene = prepare_scene(folder.parent, plan['scenes'][name])
            run_method(args, groups, scene, name, method, links, paired, first_snr=10)
    for attempt in range(2):
        retry = []
        for name, method in pending:
            folder = args.out / 'results' / name / method
            print(time.strftime('%F %T'), name, method, flush=True)
            try:
                scene = prepare_scene(folder.parent, plan['scenes'][name])
                run_method(args, groups, scene, name, method, links, paired)
            except Exception:
                traceback.print_exc()
                _json(folder / 'error.json', dict(attempt=attempt + 1, error=traceback.format_exc()))
                retry.append((name, method))
        pending = retry
        if not pending:
            break
    status = export(args.out, groups, links)
    if pending or status['trials'] != status['planned_trials']:
        raise RuntimeError(f'待复核的场景和方法，{pending}')
    _json(args.out / 'complete.json', status)
    if paired is not None:
        checked = export(revised, paired[1], links)
        if checked['trials'] != status['trials']:
            raise RuntimeError('复核组试次数与原组不一致')
        _json(revised / 'complete.json', checked)


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['root', 'camera-plan', 'train-scene', 'out', 'envs']:
        parser.add_argument('--' + key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument('--eval-path', default='')
    parser.add_argument('--matched-run', type=Path, help='已完成的分配器目录，读取剪枝输入和测试相机')
    parser.add_argument('--matched-root', type=Path, help='分配器清单内的相对场景路径根目录')
    parser.add_argument('--matched-method', choices=('fcgs', 'mesongs'))
    parser.add_argument('--ldpc-batches', nargs=3, type=int, metavar=('QPSK', '16QAM', '64QAM'),
                        help='设备实测的三个 LDPC 执行批量，保留标定配置和 AWGN 分组')
    parser.add_argument('--mcs-policy', type=Path, help='七个信噪比的实测配置。缺省保留旧五档固定链路')
    parser.add_argument('--crc-redecode-iterations', type=int,
                        help='仅对 CRC 错块使用相同软信息重新译码，保留首轮和复核两份记录')
    args = parser.parse_args()
    options = (args.matched_run, args.matched_root, args.matched_method)
    if any(options) and not all(options):
        parser.error('剪枝对照需同时设置 --matched-run、--matched-root 和 --matched-method')
    if args.matched_run:
        args.matched_run = args.matched_run.resolve()
        args.matched_root = args.matched_root.resolve()
    if args.ldpc_batches and any(n < 1 or n % NOISE_BATCH for n in args.ldpc_batches):
        parser.error(f'LDPC 执行批量须为 {NOISE_BATCH} 的正整数倍')
    args.ldpc_batches = dict(zip((2, 4, 6), args.ldpc_batches or ()))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
