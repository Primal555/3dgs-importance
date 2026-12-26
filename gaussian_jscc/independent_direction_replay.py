"""同一份收包分离方向选择和两端独立预测的影响，保护基础段。"""
from dataclasses import replace
from pathlib import Path

import torch

from .block_direction import RATIO, BlockStretch, Segment
from .block_direction_replay import energy_by_group, mixed_delivery, render_mixed
from .budgeted_allocation_evaluation import tier_hash
from .direction_distill_replay import NAMES, frozen_deliveries, packet_digest, real_views, render_paths
from .direction_distillation import overlap
from .direction_gram import response_scores, validation
from .directional_power import RANK, project
from .independent_direction import CONDITION, FREE, LOCAL, SharedDirection, pad_blocks
from .independent_direction_training import MEAN_VERSION, TRAIN, VERSION, arguments, check_source
from .known_direction_replay import Delivery
from .mean_direction import MeanResidualStretch, split_signals
from .mean_direction_model import MeanDirection
from .mean_power import VERSION as POWER_VERSION, MeanPowerDirection
from .mean_power_replay import power_signals
from .online_geometry_training import digest, load, read, write
from .paired_receiver import SNR, WIDTH
from .paired_receiver_experiment import REFS, measured
from .stable_raster import stable_rasterization


NETWORKS = {VERSION: SharedDirection, MEAN_VERSION: MeanDirection, POWER_VERSION: MeanPowerDirection}
PAIRED_RATIO = 1.45


@torch.no_grad()
def choose(model, observation, counts, variance, chunk):
    """单端接口。只对这一份观测的真实行推断方向。"""
    data, live = pad_blocks(observation, counts)
    frames = []
    for x, m in zip(data.split(chunk), live.split(chunk), strict=True):
        frame = model(x, m, variance)
        if isinstance(model, MeanDirection):
            frame = frame.repeat_interleave(LOCAL, 1)
        frames.append(frame[m])
    return torch.cat(frames)


def stretch(model, segment, frame):
    if isinstance(model, MeanPowerDirection):
        raise ValueError('分组倍率与方向需一起恢复')
    if isinstance(model, MeanDirection):
        return MeanResidualStretch(segment, frame, model.basis[:, :RANK])
    return BlockStretch(segment, frame)


@torch.no_grad()
def receive_prefix(model, observation, segment, variance, chunk):
    if isinstance(model, MeanPowerDirection):
        data, live = pad_blocks(observation, segment.counts)
        result, frames, scales = [], [], []
        for x, m in zip(data.split(chunk), live.split(chunk), strict=True):
            decoded, local, _, scale = model.transfer(x, m, variance)
            result.append(decoded[m])
            frames.append(local.repeat_interleave(LOCAL, 1)[m])
            scales.append(scale)
        return torch.cat(result), torch.cat(frames), torch.cat(scales)
    frame = choose(model, observation, segment.counts, variance, chunk)
    restored, scale = stretch(model, segment, frame).receive(observation, variance)
    return restored, frame, scale


@torch.no_grad()
def signals(model, z, noise, variance, segment, chunk, calibrated=None, *, extra_ratios=None):
    """同发射波形。matched 仅把接收方向换成发送方向，仍按块估幅。"""
    if isinstance(model, MeanPowerDirection):
        return power_signals(model, z, noise, variance, segment, chunk, calibrated, extra_ratios=extra_ratios)
    tx = choose(model, z, segment.counts, None if isinstance(model, MeanDirection) else 0., chunk)
    adaptive = stretch(model, segment, tx)
    base = model.basis[:, :RANK].expand(len(z), -1, -1)
    constant = BlockStretch(segment, base)
    sent, factor = adaptive.send(z)
    other, _ = constant.send(z)
    power = energy_by_group(z, segment)
    drift = max(float(((energy_by_group(s, segment)-power)/power.clamp_min(1.e-30)).abs().max())
                for s in (sent, other))
    restored, clean_basis, _ = receive_prefix(model, sent, segment, 0., chunk)
    shared, _ = constant.receive(other, 0.)
    if not drift < 2.e-6 or not torch.isfinite(restored).all():
        raise ValueError('分块能量或有限无噪声还原异常')
    finite = dict(natural=z[None], common=shared[None], independent=restored[None])
    noisy = dict(natural=z[None]+noise, common=torch.empty_like(noise),
                 independent=torch.empty_like(noise), matched=torch.empty_like(noise))
    scores = []
    for i, eps in enumerate(noise):
        observed = sent+eps
        decoded, rx, scale = receive_prefix(model, observed, segment, variance, chunk)
        noisy['independent'][i] = decoded
        noisy['matched'][i], _ = adaptive.receive(observed, variance)
        noisy['common'][i], _ = constant.receive(other+eps, variance)
        scores.append(torch.stack([overlap(tx, rx).mean(), (scale/factor-1).square().mean(),
                                   (decoded-noisy['matched'][i]).square().sum()/eps.square().sum()]))
    match, mse, residue = torch.stack(scores).mean(0)
    audit = dict(peak_group_energy_error=drift, finite_max_abs=float((restored-z).abs().max()),
                 finite_overlap=float(overlap(tx, clean_basis).mean()), tx_rx=float(match),
                 tx_common=float(overlap(tx, base).mean()), relative_scale_rmse=float(mse.sqrt()),
                 mismatch_error_over_noise=float(residue))
    return finite, noisy, audit, tx, sent


@torch.no_grad()
def diagnose(model, teacher, valid, tx, sent, z, noise, noisy):
    """输出确定后才读雅可比标签，混档时只衡量原全 q1 方向的迁移。"""
    u, mask = teacher.to(z.device), valid.to(z.device)
    common = model.basis[:, :RANK]
    available = model.basis if isinstance(model, MeanDirection) else model.basis[:, :FREE]
    def power(x):
        return (project(x, u).square().sum(-1)*mask).sum(dtype=torch.float64)
    original = sum(power(eps) for eps in noise)
    return dict(points=int(mask.sum()), tx_teacher=float(overlap(tx, u)[mask].mean()),
                common_teacher=float(overlap(common, u)[mask].mean()),
                available_teacher=float(overlap(available, u)[mask].mean()),
                moved_to_teacher_pct=float(100*(power(sent)-power(z))/z.double().square().sum()),
                sensitive_error={k: float(sum(power(x-z) for x in trials)/original)
                                 for k, trials in noisy.items()})


def previous_model(path, current):
    """配对回放时核对训练条件。两版完整矩阵监督必须使用同一份训练矩阵。"""
    prior = load(path)
    p = current['plan']
    old = prior['plan']
    power = p.get('version') == POWER_VERSION
    joint = power and 'group_factors' in p
    if joint:
        original = {k: v for k, v in p.items() if k not in ('group_factors', 'loss')}
        if ('group_factors' in old or not p.get('per_point_gram') or 'grams' not in p
                or set(p['group_factors']) != set(TRAIN) or prior['step'] != current['step']
                or original != {k: v for k, v in old.items() if k != 'loss'}
                or not torch.equal(prior['model']['basis'], current['model']['basis'])):
            raise ValueError('组内联合监督需要相同底座、逐点权重和训练步数的动态倍率模型')
    elif power or p.get('version') == MEAN_VERSION:
        changed = ({'version', 'gain', 'calibration'} if power else
                   {'version', 'condition', 'inputs', 'protection', 'diagnostics'})
        if (old.get('version') != (MEAN_VERSION if power else VERSION)
                or old.get('condition') != (WIDTH if power else CONDITION)
                or not old.get('per_point_gram') or 'grams' not in p or prior['step'] != current['step']
                or {k: v for k, v in p.items() if k not in changed}
                != {k: v for k, v in old.items() if k not in changed}
                or not torch.equal(prior['model']['basis'], current['model']['basis'])):
            raise ValueError('上一版方向模型与当前实验的底座、监督或步数不一致')
    elif ('grams' not in p or prior['step'] != current['step'] or old.get('per_point_gram')
            or ('grams' in old and (not p.get('per_point_gram') or old['grams'] != p['grams']))
            or {k: v for k, v in p.items() if k not in ('grams', 'loss', 'per_point_gram')}
            != {k: v for k, v in old.items() if k not in ('grams', 'loss')}
            or not torch.equal(prior['model']['basis'], current['model']['basis'])):
        raise ValueError('前一轮的初始化依据、训练条件或档案有变化')
    model = NETWORKS[old.get('version', VERSION)](torch.eye(WIDTH))
    model.load_state_dict(prior['model'])
    return model.eval().requires_grad_(False)


def report_models(folder, final, steps):
    """预先指定的中间步与末步共用一次交付和噪声采样，末步仍是正式结果。"""
    models, hashes = {}, {}
    for step in steps:
        key = f'step_{step:06}'
        if not 0 < step < final['step'] or key in models:
            raise ValueError('中间检查点需互异且早于末步')
        path = folder/(key+'.pt')
        state = load(path)
        if (state['step'] != step or state['plan'] != final['plan']
                or not torch.equal(state['model']['basis'], final['model']['basis'])):
            raise ValueError('中间检查点与本次训练不一致')
        network = NETWORKS[final['plan'].get('version', VERSION)]
        net = network(torch.eye(WIDTH))
        net.load_state_dict(state['model'])
        models[key] = net.eval().requires_grad_(False)
        hashes[key] = digest(path)
    return models, hashes


@torch.no_grad()
def predicted_signals(args, model, z, noise, variance, segment, name, spec, teacher, valid,
                      prior, reports, validation_plan, calibrated=None):
    paired_power = isinstance(prior, MeanPowerDirection)
    controls = {'a145': PAIRED_RATIO} if paired_power else None
    clean, noisy, audit, frame, sent = signals(model, z, noise, variance, segment, args.eval_chunk,
                                             calibrated, extra_ratios=controls)
    audit.update(diagnose(model, teacher, valid, frame, sent, z, noise, noisy))
    mean_model = isinstance(model, MeanDirection)
    bases = dict(independent=frame, common=model.basis[:, :RANK], jacobian=teacher.to(z.device))
    if not mean_model:
        bases['available'] = model.basis[:, :FREE]
    if prior is not None:
        old_clean, old_noisy, old_audit, old_frame, _ = signals(
            prior, z, noise, variance, segment, args.eval_chunk, PAIRED_RATIO if paired_power else None)
        if paired_power:
            clean['prior_a145'] = old_clean['uniform_ratio']
            noisy['prior_a145'] = old_noisy['uniform_ratio']
        clean['prior'] = old_clean['independent']
        noisy['prior'] = old_noisy['independent']
        audit['prior_tx_rx'] = old_audit['tx_rx']
        bases['prior'] = old_frame
        del old_clean, old_noisy, old_frame
    for label, net in (reports or {}).items():
        partial_clean, partial_noisy, partial_audit, bases[label], _ = signals(
            net.to(z.device), z, noise, variance, segment, args.eval_chunk)
        clean[label] = partial_clean['independent']
        noisy[label] = partial_noisy['independent']
        audit[label] = partial_audit
        del partial_clean, partial_noisy
    if validation_plan is not None:
        path, hashes = validation_plan
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        if args.mixed_checkpoint is not None or state['plan'] != validation(name, hashes, spec):
            raise ValueError('仅可对同一份全 q1 验证布局计算敏感度覆盖率')
        gram = state['gram'].to(z.device)
        audit['validation'] = response_scores(gram, bases, z, noisy)
        if mean_model:
            ids = segment.groups(LOCAL)
            part = 1./torch.bincount(ids)[ids]
            mass = gram.diagonal(dim1=-2, dim2=-1).sum(dtype=torch.float64)
            def captured(u):
                return ((gram @ u)*u).sum((-2, -1))
            fixed = captured(bases['common'])
            labels = ['independent', *(reports or {})]
            if isinstance(prior, MeanDirection):
                labels.append('prior')
            audit['validation']['effective_coverage'] = {
                k: float(torch.lerp(captured(bases[k]), fixed, part).sum(dtype=torch.float64)/mass)
                for k in labels}
        del state
    return clean, noisy, audit


@torch.no_grad()
def evaluate(args, model, geometry, attr, scene, tx, rx, spec, archive, teacher, valid,
             *, prior=None, validation_plan=None, reports=None, calibrated=None):
    mixed = args.mixed_checkpoint is not None
    fields = archive['fields']
    if mixed:
        attr, tx, rx, q, segments, fields, step = mixed_delivery(args, geometry, attr, scene, tx.batch, spec)
        segment = segments[0]
        teacher, valid = teacher[tx.ids.cpu()], valid[tx.ids.cpu()]
    else:
        segment = Segment.from_packet(tx.clean.tiers, tx.clean.counts, 1)
        if not tx.clean.tiers.eq(1).all() or not torch.equal(tx.ids, segment.rows):
            raise ValueError('全 q1 标签行序不一致')
    packet = tx.clean
    draws = spec['attribute_draws']
    obs = torch.stack([tx.draw(attr, seed).received for seed in draws])
    z = packet.received[:, :WIDTH]
    noise = obs[:, :, :WIDTH]-z
    key = packet_digest(packet.received, obs-packet.received, rx)
    previous = read(args.baseline/scene.name/'complete.json')
    if (previous['draws'] != list(draws) or previous['views'] != list(spec['views'])
            or fields != previous['fields'] or previous['uses'] != sum(fields.values())
            or (mixed and (previous['tier_sha256'] != tier_hash(q) or previous['step'] != step))):
        raise ValueError('历史回放的档位、视角、试次或交付开销有变化')
    if args.mean_split:
        clean, noisy, audit = split_signals(model.basis[:, :RANK], z, noise, float(rx.power)*.5,
                                             segment, teacher, valid)
    else:
        clean, noisy, audit = predicted_signals(args, model, z, noise, float(rx.power)*.5, segment,
                                                scene.name, spec, teacher, valid, prior, reports, validation_plan,
                                                calibrated)
    print(scene.name, 'same packet', previous['packet_hash'] == key, 'audit', audit, flush=True)
    views = real_views(scene, spec['views'], args.device)
    if mixed:
        views = [(c, s.to(z.device), p.to(z.device)) for c, s, p in views]
        def measure(waves, finite=False):
            return {k: render_mixed(attr, scene, packet, rx, obs, views, args.eval_chunk, x, finite)
                    for k, x in waves.items()}
        errors, finite = measure(noisy), measure(clean, True)
    else:
        data = Delivery(scene, tx, rx, views, noise, key)
        errors = {}
        names = list(noisy)
        for i in range(0, len(names), 9):
            part = {k: noisy[k] for k in names[i:i+9]}
            errors.update(render_paths(attr, data, part, args.eval_chunk))
        finite = render_paths(attr, replace(data, rx=replace(rx, power=0.), noise=noise[:1]),
                              clean, args.eval_chunk)
    current = torch.tensor(errors['natural'], dtype=torch.float64)
    past = torch.tensor(previous['mse']['awgn']['natural'], dtype=torch.float64)
    reference = dict(natural=errors['natural'], finite=finite['natural'])
    scores = {k: measured(v, finite[k], reference) for k, v in errors.items() if k not in ('matched', 'matched_gain')}
    # matched 只在有噪声时作方向归因，有限无噪声单独检查独立推断。
    matched = measured(errors['matched'], finite['natural'], reference) if 'matched' in errors else {}
    if 'matched_gain' in errors:
        given = measured(errors['matched_gain'], finite['natural'], reference)
        audit['matched_gain_delta_db'] = {k: v['delta_db'] for k, v in given.items()}
    return dict(scene=scene.name, views=spec['views'], draws=draws, packet_hash=key,
                same_packet=previous['packet_hash'] == key, references=REFS, noise_power=float(rx.power),
                previous_max_abs_db=float((10*(current/past).log10()).abs().max()),
                tier_sha256=tier_hash(q) if mixed else None, uses=sum(fields.values()), fields=fields,
                audit=audit, scores=scores, matched_delta_db={k: v['delta_db'] for k, v in matched.items()},
                mse=dict(finite=finite, awgn=errors), peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20)


def run(args):
    mixed = args.mixed_checkpoint is not None
    if args.mean_split and (args.prior_checkpoint or args.report_steps or args.validation_dir):
        raise ValueError('均值拆分检查只读取存档中的固定公共基，需单独回放')
    if (mixed != (args.reference is not None) or (mixed and args.scene not in TRAIN)
            or args.eval_chunk < 1):
        raise ValueError('混档回放需要 B80 布局和三档检查点，批量为正')
    ck = load(args.checkpoint)
    p = ck['plan']
    names = tuple(dict.fromkeys((*TRAIN, args.scene)))
    hashes = check_source(args, names)
    mean_model = p['version'] in (MEAN_VERSION, POWER_VERSION)
    if (p['version'] not in NETWORKS or p['training'] != list(TRAIN) or p['snr_db'] != SNR
            or p['steps'] != ck['step'] or p['local'] != LOCAL or p['condition'] != (WIDTH if mean_model else CONDITION)
            or (mean_model and (not p.get('per_point_gram') or 'grams' not in p))
            or p['relative_amplitude'] != RATIO or any(hashes[k] != v for k, v in p['hashes'].items())):
        raise ValueError('方向模型与训练归档不一致')
    torch.manual_seed(p['seed'])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    network = NETWORKS[p['version']]
    model = network(torch.eye(WIDTH))
    model.load_state_dict(ck['model'])
    model.to(args.device).eval().requires_grad_(False)
    prior = validation_plan = None
    if args.prior_checkpoint:
        prior = previous_model(args.prior_checkpoint, ck).to(args.device)
    out = args.out/args.scene
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(version=p['version'], training=p, checkpoint=digest(args.checkpoint), scene=args.scene,
                baseline=str(args.baseline.resolve()), layout='b80' if mixed else 'q1',
                mixed_checkpoint=digest(args.mixed_checkpoint) if mixed else None, eval_chunk=args.eval_chunk,
                cost='按实际 JSCC 复信道使用次数，沿用已知块长与正档序列，方向无新增传输',
                matched='仅用于归因，接收端使用发送端预测的方向，仍独立估计功率')
    calibrated = None
    if p['version'] == POWER_VERSION:
        if args.mean_split or 'training_ratio' not in ck:
            raise ValueError('分组倍率实验需要已完成训练场景标定的存档')
        calibrated = ck['training_ratio']
        plan.update(training_ratio=calibrated,
                    controls='固定原倍率和固定训练均值均保留本轮学到的方向，正式推断独立选择方向与倍率',
                    matched='matched_gain 只给出发送倍率，matched 同时给出方向与倍率，两者均独立估计块尺度',
                    cost='实际复信道使用次数沿用原布局，已知块长与正档序列，方向和倍率均不额外传输')
    if args.mean_split:
        plan.pop('matched')
        plan.update(version='q1_mean_split_v1', group_size=LOCAL, scene_hashes=hashes,
                    directions='公共基取自双场景训练存档，局部基来自全 q1 训练视角，在实际保留行上按组汇总',
                    receiver='诊断中两端已知同一局部基，按收包独立估计每个原始块的尺度',
                    cost='按原 JSCC 实际复信道使用计费，局部基为离线诊断条件，未在信道中传输')
    if prior is not None:
        plan['prior_checkpoint'] = digest(args.prior_checkpoint)
        if isinstance(prior, MeanPowerDirection):
            plan['paired_ratio'] = PAIRED_RATIO
            plan['prior_comparison'] = '相同收包比较联合与逐点监督。两版各自回放动态倍率及固定 1.45 倍'
    reports, hashes_by_step = report_models(args.checkpoint.parent, ck, args.report_steps)
    if reports:
        plan['report_checkpoints'] = hashes_by_step
    if args.validation_dir:
        path = args.validation_dir/args.scene/'validation_gram.pt'
        plan['validation_gram'] = digest(path)
        if mixed or read(path.with_suffix('.json'))['sha256'] != plan['validation_gram']:
            raise ValueError('验证敏感度矩阵与布局或存档不符')
        validation_plan = (path, hashes)
    if (out/'plan.json').exists() and read(out/'plan.json') != plan:
        raise ValueError('验证输出目录已占用')
    write(out/'plan.json', plan)
    for data in frozen_deliveries(args, hashes, names=(args.scene,)):
        result = evaluate(args, model, *data, prior=prior, validation_plan=validation_plan,
                          reports=reports, calibrated=calibrated)
        write(out/'complete.json', result)
        for key, row in result['scores'].items():
            print(args.scene, key, *(round(row[r]['delta_db'], 6) for r in REFS), flush=True)
        if result['matched_delta_db']:
            print(args.scene, 'matched', result['matched_delta_db'], flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--mean-split', action='store_true', help='比较公共方向、16 点共享方向及均值与差异分开保护')
    parser.add_argument('--prior-checkpoint', type=Path, help='在同一份收包中验证上一版方向模型')
    parser.add_argument('--report-steps', type=int, nargs='+', default=(),
                        help='在相同收包上同步记录本轮指定中间步的表现')
    parser.add_argument('--validation-dir', type=Path, help='全 q1 独立验证视角的渲染矩阵，仅用于评分')
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--mixed-checkpoint', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--scene', choices=NAMES, required=True)
    parser.add_argument('--eval-chunk', type=int, default=144)
    with stable_rasterization(512*2**20):
        run(parser.parse_args())
