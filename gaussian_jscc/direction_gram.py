"""训练相机上的逐高斯 16×16 渲染敏感度矩阵。保留各点的相对强度。"""
import torch

from .codeword_sensitivity import WIDTH, estimate
from .direction_distill_replay import NAMES, frozen_deliveries
from .online_geometry_training import digest, write
from .stable_raster import stable_rasterization
from .value_experiment import save


VERSION = 'q1_pilot_gram_v1'
EVALUATION = 'q1_validation_gram_v1'
FACTORS = 'q1_joint_probes_v1'


def calibration(name, hashes, spec):
    cameras, draws = spec['pilot_views'], spec['pilot_draws']
    if (len(set(cameras)) != len(cameras) or not cameras or set(cameras).intersection(spec['views'])
            or len(set(draws)) != 8 or set(draws).intersection(spec['attribute_draws'])
            or spec['fit_probes_per_draw'] != 8):
        raise ValueError('训练视角与噪声必须独立于验证，沿用原方向标定条件')
    return dict(version=VERSION, scene=name, checkpoint=hashes['layer_01.pt'],
                teacher=hashes[name+'/directions.pt'], source=hashes[name+'/plan.json'],
                cameras=list(cameras), draws=list(draws), probes=spec['fit_probes_per_draw'],
                seed=spec['selection_seed']+1, geometry_draw=spec['geometry_draw'])


def validation(name, hashes, spec):
    p = calibration(name, hashes, spec)
    if not spec['views'] or not spec['attribute_draws'] or spec['validation_probes_per_draw'] < 1:
        raise ValueError('缺少独立验证视角或噪声')
    return dict(p, version=EVALUATION, cameras=list(spec['views']), draws=list(spec['attribute_draws']),
                probes=spec['validation_probes_per_draw'], seed=spec['selection_seed']+3)


def factor_plan(name, hashes, spec):
    return dict(calibration(name, hashes, spec), version=FACTORS,
                ordering='point, draw * probes + probe, q1 real component')


def verify_factors(factors, gram):
    """对全部行核对同一批探针还原出的逐点矩阵，限制主机临时内存。"""
    if (factors.ndim != 3 or not factors.size(1) or factors.size(2) != WIDTH
            or factors.dtype != torch.float32 or gram.shape != (len(factors), WIDTH, WIDTH)):
        raise ValueError('训练探针的行数或维度错误')
    diff, power = 0., 0.
    for j, g in zip(factors.split(4096), gram.split(4096), strict=True):
        diag = j.transpose(1, 2).bmm(j)/j.size(1)
        diff += (diag-g).double().square().sum().item()
        power += g.double().square().sum().item()
    if not 0 < power or not diff < 1.e-10*power:
        raise ValueError('探针与逐点渲染矩阵不一致')
    return (diff/power)**.5


@torch.no_grad()
def trace_stats(gram, target):
    if (gram.shape != (len(target), WIDTH, WIDTH) or gram.dtype != torch.float32
            or not torch.isfinite(gram).all()):
        raise ValueError('逐点渲染矩阵无效')
    trace = gram.diagonal(dim1=-2, dim2=-1).double().sum(-1)
    if trace.sum() <= 0 or trace.min() < 0:
        raise ValueError('敏感度迹无效')
    mass = trace/trace.sum()
    captured = ((gram @ target)*target).sum(dtype=torch.float64)
    return dict(points=len(gram), responsive=int((trace > 0).sum()), trace=float(trace.sum()),
                teacher_coverage=float(captured/trace.sum()), top_point=float(mass.max()),
                top_percent=float(mass.topk(max(1, len(gram)//100)).values.sum()),
                effective_points=float(1/mass.square().sum()))


def training_matrix(path, name, hashes, spec, points, blocks, *, per_point=False):
    """两种权重都在抽块前固定。均匀抽块时，未保护白噪声的预期二次误差等于单维方差。"""
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    if state['plan'] != calibration(name, hashes, spec):
        raise ValueError('训练矩阵的权重、噪声、视角或场景不一致')
    gram = state['gram']
    if gram.shape != (points, WIDTH, WIDTH) or gram.dtype != torch.float32 or blocks < 1:
        raise ValueError('训练矩阵和收包行数不一致')
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    total = diagonal.sum(dtype=torch.float64)
    if not torch.isfinite(total) or total <= 0 or (diagonal < 0).any() or not torch.isfinite(gram).all():
        raise ValueError('训练矩阵的总迹无效')
    if per_point:
        # 只对正迹行分配等额权重。双精度计算极小迹的倒数，分块写回以限制内存峰值。
        traces = diagonal.sum(-1, dtype=torch.float64)
        active = traces > 0
        scale = torch.zeros_like(traces)
        scale[active] = (blocks/int(active.sum()))/traces[active]
        result = torch.empty_like(gram)
        for src, factor, dst in zip(gram.split(8192), scale.split(8192), result.split(8192), strict=True):
            dst.copy_(src*factor[:, None, None])
        return result
    return gram*(blocks/total)


@torch.no_grad()
def training_factors(path, name, hashes, spec, gram, live):
    """沿用原逐点矩阵的迹，保留各点对同一探针的响应符号。分块读入后常驻显存。"""
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    plan = factor_plan(name, hashes, spec)
    if state['plan'] != plan:
        raise ValueError('训练响应的模型、相机、噪声或探针顺序不同')
    raw = state['factors']
    probes = len(plan['draws'])*plan['probes']
    if (live.dtype != torch.bool or live.ndim != 2 or raw.dtype != torch.float32
            or raw.shape != (len(gram), probes, WIDTH) or gram.shape != (len(raw), WIDTH, WIDTH)
            or live.sum() != len(raw)):
        raise ValueError('组内响应与交付块或训练矩阵不匹配')
    packed = torch.zeros(*live.shape, probes, WIDTH, device=live.device, dtype=raw.dtype)
    rows = live.flatten().nonzero().flatten()
    sums = torch.zeros(5, dtype=torch.float64, device=live.device)
    for j, g, ids in zip(raw.split(8192), gram.split(8192), rows.split(8192), strict=True):
        j, g = j.to(live.device), g.to(live.device)
        weight = g.diagonal(dim1=-2, dim2=-1).sum(-1, dtype=torch.float64)
        # 归一化因子乘在雅可比上，因此取平方根。零响应行和物理块补齐行保持为零。
        norm = j.double().square().sum((1, 2))
        scale = torch.where(norm > 0., (weight/norm).sqrt(), 0.)
        factors = (j*scale[:, None, None]).float()
        packed.flatten(0, 1).index_copy_(0, ids, factors)
        # 旧归档先以 float32 累积外积再归一化。极弱响应的外积可能进入非正规数区间。
        # 核对时复现旧运算顺序。训练仍直接使用上面的有符号响应，避免先求平方再放大舍入误差。
        stored = torch.zeros_like(g)
        for part in j.split(plan['probes'], dim=1):
            stored.baddbmm_(part.transpose(1, 2), part)
        stored.div_(probes)
        trace = stored.diagonal(dim1=-2, dim2=-1).sum(-1, dtype=torch.float64)
        stored = stored.double()*torch.where(trace > 0., weight/trace, 0.)[:, None, None]
        accurate = factors.transpose(1, 2).bmm(factors)
        tiny = (weight > 0.) & (norm < probes*torch.finfo(raw.dtype).tiny)
        sums += torch.stack(((stored-g).square().sum(), g.double().square().sum(),
                             weight.masked_fill(norm > 0., 0.).sum(),
                             (accurate-g).double().square().sum(), tiny.sum()))
    diff, power, missing, actual, weak = sums.tolist()
    if not power > 0 or not diff < 1.e-4*power or missing > 0:
        raise ValueError(f'训练探针无法复现原逐点权重，残差平方和 {diff}，原能量 {power}，缺失权重 {missing}')
    if not torch.isfinite(sums).all():
        raise ValueError('组内响应校验出现非有限值')
    print(name, 'point Gram relative error', (diff/power)**.5, 'normalized factors',
          (actual/power)**.5, 'subnormal traces', int(weak), flush=True)
    return packed


def quadratic(error, gram):
    """逐高斯块对角近似，保留一个高斯内部所有实分量的交叉项。"""
    return (error*(gram @ error.unsqueeze(-1)).squeeze(-1)).sum(-1)


@torch.no_grad()
def response_scores(gram, bases, clean, signals):
    """模型完成推理后，比较各发送方向的敏感度覆盖率和同噪声下的二次误差。"""
    if gram.shape != (len(clean), WIDTH, WIDTH) or clean.shape != (len(gram), WIDTH):
        raise ValueError('验证敏感度矩阵与收包不匹配')
    trace = gram.diagonal(dim1=-2, dim2=-1).sum(dtype=torch.float64)
    if not torch.isfinite(trace) or trace <= 0:
        raise ValueError('验证敏感度总量无效')
    coverage = {key: float(((gram @ u)*u).sum(dtype=torch.float64)/trace) for key, u in bases.items()}
    energies = {key: sum(quadratic(x-clean, gram).sum(dtype=torch.float64) for x in trials)
                for key, trials in signals.items()}
    if not energies['natural'] > 0:
        raise ValueError('验证需要同一份未保护噪声')
    return dict(coverage=coverage, noise_ratio={k: float(e/energies['natural']) for k, e in energies.items()})


@torch.no_grad()
def prepare(args):
    from .independent_direction_training import TRAIN, check_source
    if not args.validation and args.scene not in TRAIN:
        raise ValueError('留出场景只用于独立验证')
    joint = getattr(args, 'group_factors', False)
    if joint and args.validation:
        raise ValueError('组内联合训练只能使用训练视角')
    names = (args.scene,)
    hashes = check_source(args, names)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.chunk < 1:
        raise ValueError('反传批量应为正')
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/args.scene/('factors.pt' if joint else 'validation_gram.pt' if args.validation else 'gram.pt')
    if path.exists():
        raise ValueError('此处已有训练矩阵')
    for _, attr, scene, tx, rx, spec, _, target, _ in frozen_deliveries(args, hashes, names=names):
        protocol = factor_plan if joint else validation if args.validation else calibration
        plan = protocol(scene.name, hashes, spec)
        if (not tx.clean.tiers.eq(1).all()
                or not torch.equal(tx.ids.cpu(), torch.arange(len(target)))
                or (not args.validation and not set(plan['cameras']).issubset(scene.record['train_view_names']))):
            raise ValueError('视角或全 q1 行序不一致')
        cameras, _ = scene.views(selected=plan['cameras'])
        result = estimate(attr, tx, rx, scene, [cameras[k] for k in plan['cameras']],
                          plan['draws'], plan['probes'], args.chunk, plan['seed'], plan['version'],
                          return_factors=joint)
        gram = result[0] if joint else result
        stats = trace_stats(gram, target)
        if joint:
            stats['gram_relative_error'] = verify_factors(result[1], gram)
        print(scene.name, plan['version'], stats, flush=True)
        payload = dict(factors=result[1]) if joint else dict(gram=gram)
        save(path, dict(plan=plan, **payload))
        write(path.with_suffix('.json'), dict(plan=plan, chunk=args.chunk, stats=stats, sha256=digest(path)))


if __name__ == '__main__':
    from .independent_direction_training import arguments
    parser = arguments()
    parser.add_argument('--scene', choices=NAMES, required=True)
    parser.add_argument('--validation', action='store_true', help='单独计算验证指标，存档与训练严格分开')
    parser.add_argument('--group-factors', action='store_true', help='保存同一组像素探针下各点的有符号渲染响应')
    parser.add_argument('--chunk', type=int, default=128)
    with stable_rasterization(512*2**20):
        prepare(parser.parse_args())
