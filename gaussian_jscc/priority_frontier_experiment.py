"""原始点云上的保留与升档联合分配。按场景采集，跨场景拟合，冻结后独立测试。"""
import gc
import time
from pathlib import Path

import torch

from . import priority_exchange_experiment as exchange
from . import raw_allocation_evaluation as raw
from .budgeted_allocation_evaluation import tier_hash
from .context_curve_experiment import specs_for
from .context_keep import original_order
from .displacement_evaluation import reference_views
from .online_geometry_training import digest, load, read, write
from .pair_frame import source_order
from .priority_cache import RenderTargets
from .priority_exchange_render import PairedPackets
from .priority_frontier import Frontier, JointValue, comparisons, describe_choices, fit
from .priority_interventions import record
from .priority_large import ORDER, PERCENTS
from .priority_panels import DRAWS, PANELS
from .priority_reallocation_experiment import anchor_for_cap
from .raw_keep_exchange import archived
from .stable_raster import stable_rasterization
from .value_experiment import save
from .value_noise import Coupling, stream_slots


TRAIN, HELD = exchange.scope(True)
VERSION = 'raw_joint_value_v1'
TRAIN_SECTIONS, TEST_SECTIONS = 2, 8


def configure(parser):
    raw.configure(parser)
    parser.add_argument('--stage', choices=('collect', 'fit', 'test'), required=True)
    parser.add_argument('--scene-name', choices=TRAIN+HELD)
    parser.add_argument('--raw-run', type=Path, help='可选，仅在选定布局后复用逐点一致的测试对照')


def schedule(plan, name, record):
    if name not in TRAIN:
        raise ValueError('留出场景不得参与生成训练监督')
    tasks = [t for row in plan['schedule'] for t in row if t['name'] == name]
    if sorted(t['percent'] for t in tasks) != sorted(PERCENTS):
        raise ValueError('训练预算不完整')
    allowed = set(record['train_view_names'])
    held = set(record['validation_view_names']+record['test_view_names'])
    for t in tasks:
        views = [v for panel in t['panels'] for v in panel]
        if (len(t['panels']) != PANELS or not all(t['panels']) or len(set(views)) != len(views)
                or not set(views).issubset(allowed) or held.intersection(views)):
            raise ValueError('训练相机重复或混入验证、测试视角')
    # 先看 B80。每个预算仍用原先对应的相机和噪声。
    return sorted(tasks, key=lambda t: PERCENTS.index(t['percent']))


def identity(args, plan, rec, selected):
    if (tuple(plan['train']) != TRAIN or tuple(plan['heldout']) != HELD or plan['snr_db'] != 10.
            or plan['objective']['lambda_s'] != 1/3 or plan['objective']['clean_photo_weight'] != 1.):
        raise ValueError('训练划分、信道或渲染目标发生变化')
    return dict(version=VERSION, allocator=digest(args.allocation_run/'selected.pt'), selected=selected,
                source={n: rec[n]['source_sha256'] for n in TRAIN}, snr=plan['snr_db'],
                noise_batch=plan['noise_batch'], budgets=list(PERCENTS), draws=DRAWS,
                train_sections=TRAIN_SECTIONS, test_sections=TEST_SECTIONS, objective=plan['objective'],
                cost=plan['cost'], protection=plan['protection'], policy_blocks=args.policy_blocks)


def options(policy, bundle, prior, net, cap, percent, args, sections):
    old, residual = bundle[4], bundle[6]
    base, bids = anchor_for_cap(policy, old, cap, residual, args.device)
    layouts, features, frozen, scores = exchange.decisions(net, prior, policy.data, base, bids, cap,
                                                          old['gaps'], percent, 10., args.policy_blocks)
    del features, frozen, bids, base
    frontier = Frontier(scores, policy.data.valid, cap, layouts['second'])
    choices = [frontier.at(n) for n in frontier.counts(sections)]
    return scores, sorted(choices, key=lambda c: c.base)


def profile(scores, data, choices, device, block_size):
    """真实候选整场预热后比较分块与整批。使用同一次统计结果，不调用优化器。"""
    results, reference = [], None
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for size in dict.fromkeys((min(len(scores), block_size), len(scores))):
            try:
                # 包含训练时的主机传输和所有候选的邻域统计。
                describe_choices(scores, data, choices, device=device, chunk=size)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                begin = time.monotonic()
                stats = describe_choices(scores, data, choices, device=device, chunk=size)
                torch.cuda.synchronize()
                elapsed = time.monotonic()-begin
                peak = torch.cuda.max_memory_allocated()//2**20
            except torch.cuda.OutOfMemoryError:
                if reference is None:
                    raise
                results.append(dict(blocks=size, error='CUDA OOM'))
                continue
            if reference is None:
                reference = stats
            results.append(dict(blocks=size, seconds=elapsed, peak_mib=peak,
                                equal=torch.equal(reference, stats)))
    fastest = min((x for x in results if x.get('equal')), key=lambda x: x['seconds'])
    return reference, fastest['blocks'], results


def describe(scene, choices, cap):
    rows = []
    for c in choices:
        fields = exchange.large.ledger(scene, c.tiers, c.uses, cap)
        q = original_order(scene, c.tiers)
        if c.base != c.uses-fields['attributes']-fields['gain']+8*c.kept+6*int((c.tiers > 0).any(1).sum()):
            raise ValueError('基础交付与完整账本不一致')
        rows.append(dict(kept=c.kept, base=c.base, uses=c.uses, fields=fields,
                         tiers=torch.bincount(q, minlength=4).tolist(), free=c.original,
                         tier_sha256=tier_hash(q), cbr_accounted=c.uses/(59*len(q))))
    paid = next(c.uses for c in choices if c.original)
    if any(not 0 <= paid-v['uses'] < 30 for v in rows):
        raise ValueError('候选未花完同一笔预算，差额超过一次最大升档')
    return rows


class Cameras:
    """每个预算的相机和原图统计只生成一次，主存保留三组，显存只驻留当前相机组。"""
    def __init__(self, scene, panels, device, objective):
        self.scene, self.panels = scene, panels
        self.device, self.objective = device, objective
        self.saved = {}

    def attach(self, packet, i, host):
        if i not in self.saved:
            names = self.panels[i]
            lookup, ref = self.scene.views(selected=names)
            cams = [lookup[n] for n in names]
            self.saved[i] = cams, RenderTargets(cams, ref, self.device, self.objective, 0)
        packet.cams, cpu = self.saved[i]
        packet.photo_errors = {}
        packet.ref = cpu
        if not host:
            packet.ref = cpu.to(self.device)


def reference_slots(free):
    ids, _, counts = source_order(free.flatten().numpy())
    return stream_slots(ids, counts, free.numpy().max(1))


def sample(scene, bundle, choice, row, task, slots, cameras, folder, batch, host):
    """每份名单独立实发。用自由组的原始行、子树首叶和增益槽匹配噪声。"""
    folder.mkdir(exist_ok=True, parents=True)
    packet = None
    samples = []
    for v, views in enumerate(task['panels']):
        attached = False
        for j in range(DRAWS):
            draw = task['first_draw']+8192*(v*DRAWS+j)

            def measure():
                nonlocal packet, attached
                if packet is None:
                    packet = PairedPackets(scene, bundle, choice.tiers, row['fields'], batch,
                                           0 if host else float('inf'))
                    cache = packet.cache
                    if cache.slots is None:
                        raise ValueError('缺少三档保护链路的配对噪声槽')
                    if not choice.original:
                        cache.align[0] = Coupling(slots, cache.slots, choice.tiers.numel())
                    # 即使全场恰好没有 q3，也给每个原始行留相同的随机数位置。
                    width = cache.attr.prefix_widths[3]
                    if cache.shape[-1] != width:
                        cache.shape = (*choice.tiers.shape, width)
                        cache.noise = cache.noise.new_empty(cache.shape)
                if not attached:
                    cameras.attach(packet, v, host)
                    attached = True
                packet.cache.start_draw(draw)
                return packet.measure(0)

            key = dict(row=row, draw=draw, views=views)
            samples.append(record(folder/f'{v}_{j}.pt', key, (3,), measure))
            print(scene.name, task['percent'], choice.kept, 'paired', len(samples), '/', PANELS*DRAWS)
        if packet is not None and attached:
            del packet.ref, packet.cams
    return torch.stack(samples).view(PANELS, DRAWS, 3)


def distortion(bundle, measurements):
    rgb, structure, clean = measurements.double().unbind(-1)
    return bundle[3].with_clean(rgb, structure, clean)['allocation_distortion']


@torch.no_grad()
def collect(args, scene, tasks, bundle, prior, net, policy, ref, folder, proof):
    chunk, completed = None, {}
    for task in tasks:
        pct = task['percent']
        path, cap = folder/f'b{pct}', ref*pct//100
        result = path/'feedback.pt'
        if result.exists():
            saved = load(result)
            if saved['proof'] != proof or saved['task'] != task or saved['cap'] != cap:
                raise ValueError('训练反馈来源已变')
            completed[str(pct)] = digest(result)
            continue
        begin = time.monotonic()
        scores, choices = options(policy, bundle, prior, net, cap, pct, args, TRAIN_SECTIONS)
        path.mkdir(exist_ok=True)
        rows = describe(scene, choices, cap)
        if chunk is None:
            stats, chunk, timing = profile(scores, policy.data, choices, args.device, args.policy_blocks)
            print('profile', timing, 'chosen', chunk)
            write(path/'profile.json', dict(timings=timing, selected=chunk))
        else:
            stats = describe_choices(scores, policy.data, choices, device=args.device, chunk=chunk)
        del scores
        print(scene.name, pct, 'kept / uses', [(c.kept, c.uses) for c in choices],
              'scoring sec', round(time.monotonic()-begin, 2))
        saved = dict(proof=proof, task=task, cap=cap, rows=rows)
        if (path/'plan.json').exists() and read(path/'plan.json') != saved:
            raise ValueError('断点的候选、模型或配对条件已变')
        write(path/'plan.json', saved)
        slots = reference_slots(next(c.tiers for c in choices if c.original))
        bank = Cameras(scene, task['panels'], args.device, bundle[3])
        values = [None]*len(choices)
        # 先测旧方案，再向保留较少和较多的两侧展开。
        pivot = next(i for i, c in enumerate(choices) if c.original)
        for i in sorted(range(len(choices)), key=lambda j: abs(j-pivot)):
            target = path/f'choice_{i}'
            start_time = time.monotonic()
            trace = []
            torch.cuda.reset_peak_memory_stats()
            values[i] = exchange.with_memory_retry(
                lambda blocks, host: sample(scene, bundle, choices[i], rows[i], task, slots, bank,
                                             target, blocks, host),
                args.blocks, bundle[2].attribute_batch, trace=trace, geometry=bundle[0])
            timing = dict(trace=trace, seconds=time.monotonic()-start_time,
                          peak_mib=torch.cuda.max_memory_allocated()//2**20,
                          distortion=float(distortion(bundle, values[i]).mean()))
            write(target/'execution.json', timing)
            print(scene.name, pct, i, timing)
        del bank, slots
        measured = torch.stack(values)
        d = distortion(bundle, measured)
        cells = comparisons(stats, [c.base for c in choices], choices[pivot].uses, d)
        save(result, dict(**saved, stats=stats, measured=measured, distortion=d, cell=cells))
        completed[str(pct)] = digest(result)
        print(scene.name, pct, 'distortions', d.mean((1, 2)).tolist())
        del choices
        gc.collect()
    write(folder/'complete.json', completed)


def train_value(root, proof, plan, records):
    """只读训练相机上的配对实发，拒绝遗漏场景、使用错位的预算或混入测试标签。"""
    keys, cells, report = {}, [], {}
    for name in TRAIN:
        folder = root/'collect'/name
        keys[name] = read(folder/'complete.json')
        for task in schedule(plan, name, records[name]):
            pct = task['percent']
            path = folder/f'b{pct}'/'feedback.pt'
            if digest(path) != keys[name][str(pct)]:
                raise ValueError('训练实测文件被更换')
            entry = load(path)
            rows, signal = entry['rows'], entry['measured']
            paid, = [v['uses'] for v in rows if v['free']]
            if (entry['task'] != task or entry['proof'] != proof
                    or signal.shape != (len(rows), PANELS, DRAWS, 3)
                    or not 0 < paid <= entry['cap']
                    or any(sum(v['fields'].values()) != v['uses'] or
                           not 0 <= paid-v['uses'] < 30 for v in rows)):
                raise ValueError('实测点云、权重、相机、噪声或成本不符')
            obj = proof['objective']
            rgb, structure, clean = signal.double().unbind(-1)
            d = (rgb+obj['clean_photo_weight']*clean)+obj['lambda_s']*structure
            if not torch.equal(d, entry['distortion']):
                raise ValueError('训练失真目标不一致')
            cell = comparisons(entry['stats'], [v['base'] for v in rows], paid, d)
            cells.append(cell)
            report[f'{name}_b{pct}'] = dict(distortions=d.mean((1, 2)).tolist(),
                                            retained=[v['kept'] for v in rows],
                                            base_cost=[v['base'] for v in rows],
                                            gain_per_share=cell['y'].tolist(),
                                            by_panel=cell['by_panel'].tolist())
    model, trace = fit(cells)
    with torch.no_grad():
        for row, cell in zip(report.values(), cells, strict=True):
            row['estimated_per_share'] = model(cell['x']).tolist()
    write(root/'fit.json', dict(cells=report, audit=trace))
    save(root/'selected.pt', dict(proof=proof, records=keys, state=model.state_dict()))
    print('fit', len(cells), 'cells', trace['before']['loss'], '->', trace['after']['loss'])


@torch.no_grad()
def allocate(model, policy, bundle, prior, net, cap, percent, args):
    """发送端整场推理。只需已装载的模型、当前点云特征和预算。"""
    scores, choices = options(policy, bundle, prior, net, cap, percent, args, TEST_SECTIONS)
    stats = describe_choices(scores, policy.data, choices, device=args.device, chunk=args.policy_blocks)
    index = model.choose(stats, choices)
    decision = dict(choice=index, values=model(stats).tolist(), terms=model.terms(stats).tolist())
    return choices[index], choices, decision


@torch.no_grad()
def test(args, scene, plan, bundle, prior, net, policy, ref, folder, proof):
    ck = load(args.out/'selected.pt')
    if ck['proof'] != proof:
        raise ValueError('测试与拟合的冻结模型或协议不一致')
    model = JointValue()
    model.load_state_dict(ck['state'])
    model.eval()
    cap = ref*80//100
    chosen, choices, decision = allocate(model, policy, bundle, prior, net, cap, 80, args)
    rows = describe(scene, choices, cap)
    meta = dict(proof=proof, checkpoint=digest(args.out/'selected.pt'), cap=cap, rows=rows,
                source=scene.record['ply_sha256'], **decision)
    if (folder/'decision.json').exists() and read(folder/'decision.json') != meta:
        raise ValueError('测试名单或推理模型改变')
    write(folder/'decision.json', meta)
    free = next(c for c in choices if c.original)
    del choices
    # 选择已经落盘，再加载相机、旧结果。部署推理没有渲染、照片或低预算名单输入。
    specs = specs_for(scene, 'test', bundle[2], plan['trials'], scenes=ORDER)
    measure = reference_views(scene, specs[0], bundle[1].attr_mean.device, objective=bundle[3], only_spec=True)
    control = None
    if args.raw_run:
        manifest = read(args.raw_run/'plan.json')
        name = scene.name
        if (manifest['checkpoint'] != proof['allocator'] or manifest['input_sha256'][name] != meta['source']
                or manifest['cost'] != proof['cost'] or manifest['split'] != 'test'
                or manifest['noise_batch'] != proof['noise_batch']):
            raise ValueError('历史对照来源或计费不一致')
        path = args.raw_run/name/'b80'
        if plan['ply'][name] == meta['source']:
            path = args.allocation_run/'test'/name/'b80'/'second'
        stored, old = archived(scene, path, specs, ref, 80)
        if torch.equal(stored, free.tiers) and old['uses'] == free.uses:
            control = dict(old, reused=str(path))

    def evaluate(key, option):
        row = raw.record_point(args, scene, folder/key, key, bundle, specs, measure, prior, net, None,
                               cap, ref, 80, layout=(option.tiers, option.uses))
        return raw.pack(row, len(scene.raw), 80)

    control = control or evaluate('free', free)
    result = control if chosen.original else evaluate('joint', chosen)
    write(folder/'complete.json', dict(free=control, joint=result, choice=decision['choice']))
    print(scene.name, 'photo', control['photo_psnr'], '->', result['photo_psnr'],
          'source', control['source_psnr'], '->', result['source_psnr'])


def run(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    name = args.scene_name
    if args.stage == 'collect' and name not in TRAIN:
        raise ValueError('只允许在三个训练场景采集监督')
    if args.stage == 'test' and not name:
        raise ValueError('需要测试场景名')
    if args.replay_archive:
        raise ValueError('原始点云训练仅使用当前场景的整场实测')
    root = args.out
    folder = root/args.stage/(name or 'shared')
    args.out = folder/'model'
    with torch.no_grad():
        plan, records, bundle, prior, net = exchange.setup(args)
        selected = raw.restore_selected(args.allocation_run, net, plan)
    args.out = root
    inputs = {n: read(args.digital_run/'results'/n/'input.json') for n in TRAIN}
    proof = identity(args, plan, inputs, selected)
    if args.stage == 'fit':
        train_value(root, proof, plan, records)
        return
    if name not in inputs:
        inputs[name] = read(args.digital_run/'results'/name/'input.json')
    record = inputs[name]
    print('GPU', torch.cuda.get_device_name(), 'free MiB', torch.cuda.mem_get_info()[0]//2**20,
          'raw', name, record['source_gaussians'], 'allocator', selected, args.stage)
    scene = raw.raw_source(name, record, records[name], args.root, plan['entries'][name])
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        policy, ref = raw.policy_for(scene, bundle, bundle[2].attribute_batch)
    print('prepared', name, 'q2', ref, 'seconds', round(time.monotonic()-begin, 2),
          'blocks', bundle[2].attribute_batch, args.policy_blocks, args.blocks,
          'peak MiB', torch.cuda.max_memory_allocated()//2**20)
    if args.stage == 'collect':
        collect(args, scene, schedule(plan, name, records[name]), bundle, prior, net, policy, ref, folder, proof)
    else:
        test(args, scene, plan, bundle, prior, net, policy, ref, folder, proof)


if __name__ == '__main__':
    options_args = exchange.large.arguments(configure=configure)
    with stable_rasterization():
        run(options_args)
