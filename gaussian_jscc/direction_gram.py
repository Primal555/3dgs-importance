"""训练相机上的逐高斯 16×16 渲染敏感度矩阵。保留各点的相对强度。"""
import torch

from .codeword_sensitivity import WIDTH, estimate
from .direction_distill_replay import NAMES, frozen_deliveries
from .online_geometry_training import digest, write
from .stable_raster import stable_rasterization
from .value_experiment import save


VERSION = 'q1_pilot_gram_v1'
EVALUATION = 'q1_validation_gram_v1'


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
    names = (args.scene,)
    hashes = check_source(args, names)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.chunk < 1:
        raise ValueError('反传批量应为正')
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/args.scene/('validation_gram.pt' if args.validation else 'gram.pt')
    if path.exists():
        raise ValueError('此处已有训练矩阵')
    for _, attr, scene, tx, rx, spec, _, target, _ in frozen_deliveries(args, hashes, names=names):
        plan = (validation if args.validation else calibration)(scene.name, hashes, spec)
        if (not tx.clean.tiers.eq(1).all()
                or not torch.equal(tx.ids.cpu(), torch.arange(len(target)))
                or (not args.validation and not set(plan['cameras']).issubset(scene.record['train_view_names']))):
            raise ValueError('视角或全 q1 行序不一致')
        cameras, _ = scene.views(selected=plan['cameras'])
        gram = estimate(attr, tx, rx, scene, [cameras[k] for k in plan['cameras']],
                        plan['draws'], plan['probes'], args.chunk, plan['seed'], plan['version'])
        stats = trace_stats(gram, target)
        print(scene.name, plan['version'], stats, flush=True)
        save(path, dict(plan=plan, gram=gram))
        write(path.with_suffix('.json'), dict(plan=plan, chunk=args.chunk, stats=stats, sha256=digest(path)))


if __name__ == '__main__':
    from .independent_direction_training import arguments
    parser = arguments()
    parser.add_argument('--scene', choices=NAMES, required=True)
    parser.add_argument('--validation', action='store_true', help='单独计算验证指标，存档与训练严格分开')
    parser.add_argument('--chunk', type=int, default=128)
    with stable_rasterization(512*2**20):
        prepare(parser.parse_args())
