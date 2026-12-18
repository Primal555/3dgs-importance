"""固定本次发送布局，采集跨块升档与 q0 重开监督。预算保持仅用于训练探针。"""
from dataclasses import dataclass
import time

import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_search_experiment import directional
from .online_geometry_training import load
from .priority_cache import SenderCache, RenderTargets, resident_limit
from .priority_panels import DRAWS, PANELS, camera_panels
from .priority_residual_experiment import training_specs
from .sibling_geometry import BLOCK
from .value_experiment import save
from .value_feedback import Predictions, dense_labels


@dataclass
class Intervention:
    layout: torch.Tensor
    # 两个扁平 Morton 行号及所竞争的增量。0 是保留，1 和 2 是两道升档。
    pairs: torch.Tensor
    groups: torch.Tensor

    def membership(self, base):
        # 带噪收包与直解点云的块内顺序不同。两者都按整个原始块关联到同一次干预。
        counts = (base > 0).sum(1)
        if not torch.equal(counts, (self.layout > 0).sum(1)):
            raise ValueError('成对干预改变了原块的保留数')
        return self.groups.repeat_interleave(counts).repeat(2)


def intervene(base, valid, low, high, level):
    """重开同块的一对，或在两个区域间转让一份增强层。每个块只参加一组。"""
    rows, donors = low//BLOCK, high//BLOCK
    members = torch.cat((rows, donors)) if level else rows
    if (level not in (0, 1, 2) or not len(low) or low.shape != high.shape
            or min(int(low.min()), int(high.min())) < 0 or max(int(low.max()), int(high.max())) >= base.numel()
            or (not level and not torch.equal(rows, donors)) or len(members.unique()) != len(members)
            or not valid.flatten()[torch.cat((low, high))].all()
            or not (base.flatten()[low] == level).all() or not (base.flatten()[high] == level+1).all()):
        raise ValueError('干预必须使用真实的相邻档点对，且块之间不能重叠')
    q = base.contiguous().clone()
    q.view(-1)[low], q.view(-1)[high] = level+1, level
    if not torch.equal(q.amax(1), base.amax(1)):
        raise ValueError('转让增强层改变了块增益开销')
    groups = torch.full((len(base),), -1, dtype=torch.long)
    groups[rows] = groups[donors] = torch.arange(len(rows))
    return Intervention(q, torch.stack((low, high, torch.full_like(low, level)), 1), groups)


def explore(base, valid, bids, seed):
    """靠近三道边界的点优先。跨块候选按剩余名额组成互不相交的区域对。"""
    if (base.shape != valid.shape or base.size(1) != BLOCK or bids.shape != (*base.shape, 3)
            or base[~valid].any() or not bids[valid].isfinite().all()):
        raise ValueError('原始候选名单与各增量分数不匹配')
    rng = torch.Generator().manual_seed(seed)
    for k in range(3):
        incoming = valid & (base == k)
        outgoing = valid & (base == k+1)
        scores = bids[..., k]
        left = scores.masked_fill(~incoming, -torch.inf).argsort(dim=1, descending=True, stable=True)
        right = scores.masked_fill(~outgoing, torch.inf).argsort(dim=1, stable=True)
        # 两侧候选的块增益保持不变。q0 重开不得触及填充点。
        active = incoming.any(1) & outgoing.any(1)
        can_give = (base > k).sum(1) >= 2
        seen = set()
        for width in (2, 6, 12, 24):
            if k == 0:
                rows = donors = torch.where(active)[0]
            else:
                # 仅接收端需要已有该增强层。只含高档的块也可出让名额。
                recipient = incoming.any(1) & (base > k).any(1)
                donor = outgoing.any(1) & can_give
                shared = torch.where(recipient & donor)[0]
                shared = shared[torch.randperm(len(shared), generator=rng)]
                a, b = torch.where(recipient & ~donor)[0], torch.where(donor & ~recipient)[0]
                n = min(len(shared), max(0, (len(shared)+len(b)-len(a))//2))
                rows, donors = torch.cat((a, shared[:n])), torch.cat((b, shared[n:]))
                size = min(len(rows), len(donors))
                rows = rows[torch.randperm(len(rows), generator=rng)[:size]]
                donors = donors[torch.randperm(len(donors), generator=rng)[:size]]
            if not len(rows):
                continue

            def sample(order, mask, ids):
                count = mask[ids].sum(1).clamp_max(width)
                offset = (torch.rand(len(ids), generator=rng)*count).long()
                return ids*BLOCK+order[ids, offset]
            lo, hi = sample(left, incoming, rows), sample(right, outgoing, donors)
            keys = list(zip(lo.tolist(), hi.tolist()))
            take = torch.tensor([p not in seen for p in keys])
            seen.update(keys)
            if take.any():
                yield intervene(base, valid, lo[take], hi[take], k)


def record(path, meta, shape, compute):
    if not path.is_file():
        x = compute().detach().cpu()
        if x.shape != shape or not x.isfinite().all():
            raise ValueError(f'收益尺寸或数值异常 {path}')
        save(path, dict(meta=meta, data=x))
    row = load(path)
    x = row['data']
    if row['meta'] != meta or x.shape != shape or not x.isfinite().all():
        raise ValueError(f'断点中的布局、相机、噪声或标签不一致 {path}')
    return x


@torch.no_grad()
def collect(scene, attr, model, config, objective, base, valid, bids, fields, folder, seed, batch, fraction,
            *, schedule=None, offload=False):
    options = list(explore(base, valid, bids, seed+509))
    if {int(o.pairs[0, 2]) for o in options} != {0, 1, 2}:
        raise ValueError('训练集必须覆盖重开与两种跨块升档')
    pairs = torch.cat([o.pairs for o in options])
    hashes = [tier_hash(o.layout) for o in options]
    basic = dict(base=tier_hash(base), fields=fields)
    if schedule is None:
        names, draws = training_specs(scene, seed)
        panels = camera_panels(scene, seed, names)
        first_draw = draws[0]+10_000_000
    else:
        panels, first_draw = schedule
        views = [name for panel in panels for name in panel]
        if (len(panels) != PANELS or min(map(len, panels)) < 4 or len(views) != len(set(views))
                or not set(views).issubset(scene.record['train_view_names'])):
            raise ValueError('每轮需要三组互不重叠的训练相机')
    groups = [o.membership(base) for o in options]
    replay = None
    clean = {}
    entries = torch.bincount(pairs[:, 2]).tolist()
    print(scene.name, 'pairs keep/12/23', entries, 'training layouts', len(options), flush=True)
    # 大场景需要同时保留多份整场预测和渲染反传工作区。只转移可重用的缓存。
    reserve = max(0, len(scene.raw)-700_000)*4608
    limit = 0 if offload else max(0, resident_limit(fraction)-reserve)
    start = time.monotonic()

    def prepare():
        nonlocal replay
        if replay is not None:
            return
        replay = SenderCache(scene, attr, batch, config, fields, base, limit)
        clean[-1] = replay.append(base, clean=True)
        for j, o in enumerate(options):
            if not o.pairs[0, 2]:
                clean[j] = replay.append(o.layout, clean=True)
                if torch.cuda.memory_allocated() > limit:
                    clean[j] = clean[j].cpu().pin_memory()
            else:
                replay.append(o.layout)
        print(scene.name, 'encoded', len(replay.packets), 'host', replay.host, 'sec',
              round(time.monotonic()-start, 1), flush=True)

    surveyed, gains, direct = [], [], []
    for v, names in enumerate(panels):
        ref = cams = targets = None

        def ready():
            nonlocal ref, cams, targets
            prepare()
            if targets is None:
                lookup, ref = scene.views(selected=names)
                cams = [lookup[n] for n in names]
                targets = RenderTargets(cams, ref, replay.device, objective, limit)
                print(scene.name, 'panel', v+1, 'host views', targets.host, 'resident MiB',
                      torch.cuda.memory_allocated()//2**20, flush=True)

        # 独立的全点监督用另一段噪声。每点都可在零存在门控处获得三档及照片反馈。
        shadow_draw = first_draw+8192*(100+v)

        def survey():
            ready()
            replay.start_draw(shadow_draw)
            if not v:
                replay.check_packet(base, 0)
                replay.check_packet(options[0].layout, 1)
                replay.check_packet(options[-1].layout, len(options))
            actual = replay.receive(model, 0), clean[-1]
            uniform = Predictions(model, attr, scene, valid, shadow_draw, config.attribute_batch, batch)
            with torch.enable_grad():
                return dense_labels(scene, base, actual, uniform, cams, targets, targets,
                                    torch.Generator().manual_seed(seed+v))
        meta = dict(**basic, views=names, draw=shadow_draw, fold_seed=seed+v)
        shadow = record(folder/f'shadow_{v}.pt', meta, (*base.shape, 7), survey)
        zero = valid & (base == 0)
        print(scene.name, 'q0 nonzero', int(shadow[zero].any(1).sum()), '/', int(zero.sum()), flush=True)
        surveyed.append(shadow)
        clean_parts = []
        for j, option in enumerate(options):
            if option.pairs[0, 2]:
                clean_parts.append(torch.zeros(len(option.pairs), dtype=torch.double))
                continue

            def photo_delta():
                ready()
                other = clean[j].to(replay.device, non_blocking=True)
                return -directional(clean[-1], other, groups[j], len(option.pairs), cams, ref,
                                    objective, clean=True)
            meta = dict(**basic, views=names, proposal=hashes[j])
            clean_parts.append(record(folder/f'clean_{v}_{j}.pt', meta, (len(option.pairs),), photo_delta))
        direct.append(torch.cat(clean_parts))
        for i in range(DRAWS):
            draw = first_draw+8192*(v*DRAWS+i)
            before = None
            chunks = []
            for j, option in enumerate(options):
                def measure():
                    nonlocal before
                    ready()
                    if before is None:
                        replay.start_draw(draw)
                        before = replay.receive(model, 0)
                    after = replay.receive(model, j+1)
                    return -directional(before, after, groups[j], len(option.pairs), cams, targets,
                                        targets, clean=False)
                meta = dict(**basic, views=names, proposal=hashes[j], draw=draw)
                chunks.append(record(folder/f'draw_{v}_{i}_{j}.pt', meta, (len(option.pairs),), measure))
            before = None
            gains.append(torch.cat(chunks))
            print(scene.name, 'draw', len(gains), 'sec', round(time.monotonic()-start, 1),
                  'peak MiB', torch.cuda.max_memory_allocated()//2**20, flush=True)
        del ref, cams, targets
    return dict(pairs=pairs, channel=torch.stack(gains, 1), direct=torch.stack(direct, 1),
                shadow=torch.stack(surveyed, 2), views=panels, first_draw=first_draw)
