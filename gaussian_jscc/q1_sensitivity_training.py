"""用当前 q1 的独立关闭保护路径刷新训练目标，不使用验证视图或方向标签。"""
import time

import torch

from .attribute_context_layout import scene_layout
from .codeword_sensitivity import estimate
from .context_allocation_cost import AllocationUses
from .context_keep import original_order
from .context_wire_calibration import Transmission
from .context_wire_experiment import receive
from .optimization import preserved_rng
from .q1_direction_link import SNR
from .q1_render_sensitivity import Inputs, sensitivity_loss


BOOTSTRAP = (1, 51, 201, *range(501, 6001, 500))
RENDER = tuple(range(1, 375, 64))
PROBE_COUNT = 4
PROBE_VIEWS = 4
DRAWS = 2
PREDICTOR_LR = 3.e-4
BYPASS = 8


def protocol():
    return dict(bootstrap_visits=list(BOOTSTRAP), render_visits=list(RENDER), per_scene=True,
                reference='current unprotected pre-repair q1, train cameras only, every fifth refresh q0/q1',
                views=PROBE_VIEWS, probes_per_draw=PROBE_COUNT, draws=DRAWS,
                predictor='trace-normalized render Gram matrix + robust log trace, separate Adam',
                predictor_lr=PREDICTOR_LR, main='fixed prediction, learned gain and q1 channel',
                bypass_every=BYPASS, strata='scene, phase, layout and noise condition',
                paired=['learned', 'off', 'shuffled', 'random_matched'])


def bypass_visits(sequence):
    counts = {}
    out = []
    for finite, mixed, _ in sequence:
        key = (finite, mixed)
        counts[key] = counts.get(key, 0) + 1
        out.append(counts[key] % BYPASS == 0)
    return out


def configure_optimizers(model, main, saved=None):
    predictor = model.direction_sender.estimator
    own = set(predictor.parameters())
    for group in main.param_groups:
        group['params'] = [p for p in group['params'] if p not in own]
    opt = torch.optim.Adam(predictor.parameters(), lr=PREDICTOR_LR)
    if saved is not None:
        opt.load_state_dict(saved)
    return opt


def fit_snapshot(predictor, opt, chunks, gram, ids, seed, batch=32):
    """每个目标和其发送特征来自同一次前向，按原块打散训练。"""
    device = next(predictor.parameters()).device
    # q0 移除后只传 q1，真实收包必须保留原始 Morton 槽之间的相对次序。
    inputs = Inputs(*(torch.cat(group) for group in zip(*chunks)))
    chunks.clear()
    rows = inputs.active.flatten().nonzero().flatten()
    if not torch.equal(rows, ids) or len(gram) != len(rows):
        raise ValueError('敏感度与发送特征的有效点行序不一致')
    if not torch.isfinite(gram).all():
        raise FloatingPointError('渲染敏感度矩阵出现非有限值')
    index = inputs.active.long().flatten().cumsum(0).view_as(inputs.active)-1
    gram = gram.to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    sums = {}
    batches = 0
    for blocks in torch.randperm(len(inputs.active), generator=rng, device=device).split(batch):
        x = Inputs(*(v[blocks] for v in inputs))
        g = gram[index[blocks][x.active]]
        opt.zero_grad(set_to_none=True)
        result = sensitivity_loss(predictor(x, SNR), x.active, g)
        if result is None:
            continue
        loss, stats = result
        if not torch.isfinite(loss):
            raise FloatingPointError('渲染敏感度拟合损失异常')
        loss.backward()
        stats['grad_norm'] = torch.nn.utils.clip_grad_norm_(predictor.parameters(), float('inf'),
                                                          error_if_nonfinite=True)
        stats['basis_grad'] = predictor.output.weight.grad.norm()
        opt.step()
        for k, v in stats.items():
            if k != 'count':
                sums[k] = sums.get(k, 0.) + v.detach()*stats['count']
        sums['count'] = sums.get('count', 0) + stats['count']
        batches += 1
    opt.zero_grad(set_to_none=True)
    if not batches:
        raise ValueError('训练视角未测到任何有效响应')
    count = int(sums.pop('count'))
    return dict(responsive=count, batches=batches, **{k: float(v/count) for k, v in sums.items()})


def refresh(model, optimizer, bank, phase, visit, cameras, args):
    visits = BOOTSTRAP if phase == 'bootstrap' else RENDER
    if visit not in visits:
        return None
    scene, source = bank.scene, bank.source
    if scene.spec['role'] != 'train' or len(cameras) < PROBE_VIEWS:
        raise ValueError('敏感度刷新需要训练场景及训练相机')
    names = [str(c.image_name) for c in cameras[:PROBE_VIEWS]]
    if not set(names) <= set(scene.record['train_view_names']):
        raise ValueError('敏感度监督不能访问留出视角')
    index = visits.index(visit)
    mixed = (index+1) % 5 == 0
    seed = 420000000+bank.seed+index*40961+(10000000 if phase == 'render' else 0)
    start = time.monotonic()
    device = model.attr_mean.device
    sender = model.direction_sender
    chunks = []
    model.eval()
    with preserved_rng(device):
        if mixed:
            layout = torch.cat([q.flatten() for q in scene_layout(scene, 1, seed)])
            labels = original_order(source, layout)
        else:
            labels = torch.ones(len(scene.raw), dtype=torch.long)
        fields = AllocationUses(source, labels, 1).fields
        with sender.route(bypass=True, capture=chunks.append):
            tx = Transmission(model, source, labels, scene.record['blocks_per_batch'], args.probe_blocks)
        with torch.no_grad():
            packet, rx = receive(bank.model, model, source, tx, seed, fields)
            del packet
        draws = [seed+8192*i for i in range(DRAWS)]
        gram = estimate(model, tx, rx, source, cameras[:PROBE_VIEWS], draws, PROBE_COUNT,
                        args.probe_blocks, seed+1, f'sensitivity {phase} {visit}')
        ids = tx.ids
        del tx, rx
        sender.estimator.train()
        stats = fit_snapshot(sender.estimator, optimizer, chunks, gram, ids, seed+2)
    stats.update(views=names, mixed=mixed, draws=draws, seconds=time.monotonic()-start)
    print(f"{scene.name} {phase} {visit} sensitivity: {stats['responsive']} points, "
          f"{stats['batches']} updates, coverage={stats['coverage']:.4f}, {stats['seconds']:.1f}s", flush=True)
    return stats
