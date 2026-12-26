"""训练相机上的逐高斯 16×16 渲染敏感度矩阵。保留各点的相对强度。"""
import torch

from .codeword_sensitivity import WIDTH, estimate
from .direction_distill_replay import frozen_deliveries
from .online_geometry_training import digest, write
from .stable_raster import stable_rasterization
from .value_experiment import save


VERSION = 'q1_pilot_gram_v1'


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


def training_matrix(path, name, hashes, spec, points, blocks):
    # 只用场景总迹归一化。均匀抽一个块时，未保护白噪声的预期二次误差等于单维方差。
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    if state['plan'] != calibration(name, hashes, spec):
        raise ValueError('训练矩阵的权重、噪声、视角或场景不一致')
    gram = state['gram']
    if gram.shape != (points, WIDTH, WIDTH) or gram.dtype != torch.float32 or blocks < 1:
        raise ValueError('训练矩阵和收包行数不一致')
    total = gram.diagonal(dim1=-2, dim2=-1).sum(dtype=torch.float64)
    if not torch.isfinite(total) or total <= 0 or not torch.isfinite(gram).all():
        raise ValueError('训练矩阵的总迹无效')
    return gram*(blocks/total)


def quadratic(error, gram):
    """逐高斯块对角近似，保留一个高斯内部所有实分量的交叉项。"""
    return (error*(gram @ error.unsqueeze(-1)).squeeze(-1)).sum(-1)


@torch.no_grad()
def prepare(args):
    from .independent_direction_training import check_source
    names = (args.scene,)
    hashes = check_source(args, names)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.chunk < 1:
        raise ValueError('反传批量应为正')
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/args.scene/'gram.pt'
    if path.exists():
        raise ValueError('此处已有训练矩阵')
    for _, attr, scene, tx, rx, spec, _, target, _ in frozen_deliveries(args, hashes, names=names):
        plan = calibration(scene.name, hashes, spec)
        if (not tx.clean.tiers.eq(1).all()
                or not torch.equal(tx.ids.cpu(), torch.arange(len(target)))
                or not set(plan['cameras']).issubset(scene.record['train_view_names'])):
            raise ValueError('必须使用训练视角和全 q1 的原始行序')
        cameras, _ = scene.views(selected=plan['cameras'])
        gram = estimate(attr, tx, rx, scene, [cameras[k] for k in plan['cameras']],
                        plan['draws'], plan['probes'], args.chunk, plan['seed'], 'pilot')
        stats = trace_stats(gram, target)
        print(scene.name, 'pilot stats', stats, flush=True)
        save(path, dict(plan=plan, gram=gram))
        write(path.with_suffix('.json'), dict(plan=plan, chunk=args.chunk, stats=stats, sha256=digest(path)))


if __name__ == '__main__':
    from .independent_direction_training import TRAIN, arguments
    parser = arguments()
    parser.add_argument('--scene', choices=TRAIN, required=True)
    parser.add_argument('--chunk', type=int, default=128)
    with stable_rasterization(512*2**20):
        prepare(parser.parse_args())
