"""同档交换、全点重开及整组实测联合训练，分别检查梯度强度与方向。"""
from itertools import combinations

import torch
from torch.nn import functional as F

from .priority_exchange import SeparatedExchange
from .sibling_geometry import BLOCK


PAIR_TASKS = ('reopen', 'q2', 'q3', 'shadow')
GROUP_TASKS = ('keep', 'upgrade', 'linked')
PAIR_BATCH = 2048


def portfolio_rows(edits, frozen, radius):
    """以增量实际使用次数作权重，对比每单位预算的边际报价。"""
    rows, k, sign = edits.flatten(0, 1).T
    # keep 只在 n=4j+1 <-> 4j+2 时交换。linked 在同一块内换人，保留数固定。
    same_block = (rows//BLOCK).view(len(edits), -1)
    linked = torch.equal(same_block, same_block[:, :1].expand_as(same_block))
    # 同块换人不改变坐标树的字段长度。跨块保点再计入 12 次新增的坐标传输。
    weights = sign*sign.new_tensor([8 if linked else 20, 16, 24])[k]
    if not (weights.view(len(edits), -1).sum(1) == 0).all():
        raise ValueError('跨档报价的两侧开销不相等')
    coeff = weights.double()/weights.clamp_min(0).sum()
    prior = float((coeff*frozen.flatten(0, 1)[rows, k]).sum()/radius)
    return dict(rows=rows, k=k, coeff=coeff.float(), prior=prior)


def compact(features, valid, labels, group, options, report, frozen, radius, name):
    """实际点对和整组干预只保留参与行。区域与全场统计始终基于全部有效点。"""
    pair, gap, target, weight = labels
    portfolios = []
    for option, row in zip(options, report, strict=True):
        if row['name'] != option.name or not 0 <= row['confidence'] <= 1:
            raise ValueError('实测标签与动作不对应')
        item = portfolio_rows(option.edits, frozen, radius)
        item.update(task=option.name.split('_')[0], gain=row['gain'], confidence=row['confidence'])
        portfolios.append(item)
    if [o.name for o in options] != ['keep_forward', 'keep_reverse', 'upgrade_forward',
                                      'upgrade_reverse', 'linked']:
        raise ValueError('未能覆盖保点、跨档升档和邻域组合三类实测')
    ids = torch.unique(torch.cat([pair[:, :2].flatten(), *(p['rows'] for p in portfolios)]))
    if (not len(ids) or ids.min() < 0 or ids.max() >= valid.numel()
            or not valid.flatten()[ids].all() or group.shape != weight.shape):
        raise ValueError('训练行号或任务标签有误')
    for item in portfolios:
        item['rows'] = torch.searchsorted(ids, item['rows'].contiguous())
    index = torch.searchsorted(ids, pair[:, :2].contiguous())
    return dict(name=name, x=features['x'].flatten(0, 1)[ids], block=ids//BLOCK,
                summary=features['summary'], mass=features['mass'], group=group, ids=ids,
                pairs=torch.cat((index, pair[:, 2:]), 1), gap=gap, target=target,
                weight=weight, portfolios=portfolios)


def portfolio_logit(scores, item):
    """对整组只产生一个 logit，联合测量不拆成互相独立的逐点标签。"""
    return item['prior']+(scores[item['rows'], item['k']]*item['coeff']).sum()


def choice_loss(score, items):
    """维持原名单、正向交换、反向交换共同竞争。两边都退化时保留损失幅度之差。"""
    logits = torch.stack([score.new_zeros(()), *(portfolio_logit(score, p) for p in items)])
    prior = score.new_tensor([0., *(p['prior'] for p in items)]).softmax(0)
    gains = score.new_tensor([0., *(p['gain'] for p in items)])
    weights = score.new_tensor([p['confidence'] for p in items])
    # 以相机和噪声配对后的失真差决定目标。组内归一化保留相对大小，低一致性组退回先验。
    scale = gains.abs().amax().clamp_min(1.e-20)
    preference = (gains/scale).softmax(0)
    target = torch.lerp(prior, preference, weights.mean())
    return -(target*logits.log_softmax(0)).sum()


def losses(net, sample):
    score = net(sample['x'], sample['block'], sample['summary'], sample['mass'], sample.get('owner'))
    a, b, k = sample['pairs'].T
    logits = sample['gap']+(score[a, k]-score[b, k])
    bce = F.binary_cross_entropy_with_logits(logits, sample['target'], reduction='none')
    parts = bce*sample['weight']
    tasks = {key: parts[sample['group'] == i].sum() for i, key in enumerate(PAIR_TASKS)}
    if isinstance(net, SeparatedExchange):
        # 训练时整表计算两个场景动作，不让某一预算独占整个更新。
        # 诊断时分别计算每个单元的梯度，避免平均后相互抵消。
        price = net.controls(sample['control_summary'])
        error = F.smooth_l1_loss(price, sample['control_target'], reduction='none')
        tasks['keep'], tasks['upgrade'] = error.mean(0).unbind()
        item = sample['portfolios'][-1]
        if item['task'] != 'linked':
            raise ValueError('缺少同块重开和邻居升档的实测')
        local = (score[item['rows'], item['k']]*item['coeff']).sum()
        tasks['linked'] = F.smooth_l1_loss(local, sample['linked_target'])
        # 局部锚点只约束同一增量内的排序分差。全场价不参与此项。
        tasks['anchor'] = .025*(score[a, k]-score[b, k]).square().mean()
        return tasks
    for task in GROUP_TASKS:
        tasks[task] = choice_loss(score, [p for p in sample['portfolios'] if p['task'] == task])
    tasks['anchor'] = .025*score.square().mean()
    return tasks


def cosine(a, b):
    denom = a.norm()*b.norm()
    if not denom.isfinite():
        raise FloatingPointError('梯度出现非有限值')
    return float((a @ b)/denom) if denom > 1.e-16 else None


def audit(net, tasks):
    """对同一权重、同一批次做分项求导。梯度范数包含权重，零向量不标作一致或相反。"""
    params = tuple(net.parameters())
    slices = {key: [i for i, (name, _) in enumerate(net.named_parameters()) if name.startswith(key+'.')]
              for key in ('point', 'pool', 'region', 'scene')}
    vectors, norms = {}, {}
    for task, loss in tasks.items():
        gradients = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        gs = [torch.zeros_like(p).flatten() if g is None else g.flatten() for p, g in zip(params, gradients)]
        vectors[task] = torch.cat(gs)
        norms[task] = {k: torch.cat([gs[i] for i in indices]).norm() for k, indices in slices.items()}
    norms = {key: {k: float(v) for k, v in vals.items()} for key, vals in norms.items()}
    total = sum(vectors.values())
    if not total.isfinite().all() or total.norm() == 0:
        raise FloatingPointError('分配训练没有有效梯度')
    # 在同一向量空间比较。任务独占的参数不会产生虚假的负内积。
    pairs = {a+'__'+b: cosine(vectors[a], vectors[b]) for a, b in combinations(tasks, 2)}
    total_norm = float(total.norm())
    relative = {task: float(g.norm())/total_norm for task, g in vectors.items()}
    return dict(total=total_norm, heads=norms, relative=relative, cosines=pairs), total.detach()


class TrainingPool:
    """旧版全场混洗和 2048 点对批量。每批另取一个场景的整组实测，保持场景权重相同。"""
    def __init__(self, samples, device):
        self.device = device
        self.names = [s['name'] for s in samples]
        if len(set(self.names)) != len(samples):
            raise ValueError('同一轮每个场景只提供一组样本')
        pairs, blocks, mass = [], [], []
        self.probes, self.starts = [], [0]
        offset = region = 0
        for sample in samples:
            block = sample['block']
            blocks.append(block+region)
            mass.append(sample['mass'])
            p = sample['pairs'].clone()
            p[:, :2] += offset
            pairs.append(p)
            self.starts.append(self.starts[-1]+len(p))
            # 整组标签保留完整成员，仅替换为本次前向的行号。
            members, items = [], []
            count = 0
            for item in sample['portfolios']:
                rows = item['rows']
                members.append(rows+offset)
                index = torch.arange(count, count+len(rows), device=device)
                items.append(dict(item, rows=index, k=item['k'].to(device), coeff=item['coeff'].to(device)))
                count += len(rows)
            self.probes.append((torch.cat(members).to(device), items))
            offset += len(block)
            region += len(sample['mass'])
        self.pairs = torch.cat(pairs).to(device)
        self.block = torch.cat(blocks).to(device)
        self.summary = torch.cat([s['summary'][:-1] for s in samples]+
                                 [s['summary'][-1:] for s in samples]).to(device)
        self.mass = torch.block_diag(*(m[None] for m in mass)).to(device)
        self.owner = torch.repeat_interleave(torch.arange(len(mass)), torch.tensor([len(m) for m in mass])).to(device)
        self.labels = {k: torch.cat([s[k] for s in samples]).to(device) for k in ('group', 'gap', 'target')}
        self.feedback = None
        if any('feedback' in s for s in samples):
            self.feedback = torch.tensor([s['feedback']['target'] for s in samples], device=device)
            if self.feedback.shape != (len(samples), 3) or not self.feedback.isfinite().all():
                raise ValueError('缺失跨档或同块实测目标')
        # 恢复三类同档各 1，重开辅助 .25 的相对权重。场景不随点数加权。
        self.weight = torch.cat([s['weight']*(len(self.pairs)/len(samples)) for s in samples]).to(device)
        features = torch.cat([s['x'] for s in samples])
        if device.type == 'cuda' and features.numel()*features.element_size() > torch.cuda.mem_get_info()[0]-2**30:
            self.x = features
            print('feature bank on host, selected rows only', flush=True)
        else:
            self.x = features.to(device)

    def batch(self, idx, scene, *, diagnostic=False):
        members, items = self.probes[scene]
        pair = self.pairs[idx]
        ids = torch.cat((members, pair[:, :2].flatten()))
        local = torch.arange(len(pair)*2, device=self.device).reshape(-1, 2)+len(members)
        x = self.x[ids] if self.x.device == ids.device else self.x[ids.cpu()].to(self.device)
        weights = self.weight[idx]/len(pair)
        if diagnostic:
            weights = weights*((self.starts[scene+1]-self.starts[scene])*len(self.names)/len(self.pairs))
        batch = dict(x=x, block=self.block[ids], owner=self.owner, summary=self.summary, mass=self.mass,
                     pairs=torch.cat((local, pair[:, 2:]), 1), weight=weights, portfolios=items,
                     **{k: v[idx] for k, v in self.labels.items()})
        if self.feedback is not None:
            take = slice(scene, scene+1) if diagnostic else slice(None)
            batch.update(control_summary=self.summary[-len(self.names):][take],
                         control_target=self.feedback[take, :2], linked_target=self.feedback[scene, 2])
        return batch


def diagnostics(net, pool, seed):
    """单独的采样器固定各场景检查点对，整组实测全部参与。检查不改变训练抽样和优化器。"""
    rows, vectors = {}, {}
    rng = torch.Generator().manual_seed(seed)
    for i, name in enumerate(pool.names):
        a, b = pool.starts[i:i+2]
        idx = torch.randperm(b-a, generator=rng)[:PAIR_BATCH].to(pool.device)+a
        tasks = losses(net, pool.batch(idx, i, diagnostic=True))
        info, vectors[name] = audit(net, tasks)
        rows[name] = dict(info, pairs=len(idx), loss={k: float(v.detach()) for k, v in tasks.items()})
        if isinstance(net, SeparatedExchange):
            actual = net.controls(pool.summary[len(pool.owner)+i]).detach().tolist()
            rows[name]['controls'] = actual
            rows[name]['control_target'] = pool.feedback[i, :2].tolist()
            if (any(info['heads'][t]['scene'] for t in (*PAIR_TASKS, 'linked', 'anchor')) or
                    any(info['heads'][t][h] for t in ('keep', 'upgrade') for h in ('point', 'region', 'pool'))):
                raise RuntimeError('全场预算梯度与局部排序梯度串扰')
        del tasks
    angles = {a+'__'+b: cosine(vectors[a], vectors[b]) for a, b in combinations(vectors, 2)}
    return dict(scene=rows, across_scenes=angles)


@torch.enable_grad()
def update(net, optimizer, samples, seed, epochs):
    if not samples or epochs < 1:
        raise ValueError('缺少训练场景或更新轮次')
    net.train()
    device = net.radius.device
    pool = TrainingPool(samples, device)
    if isinstance(net, SeparatedExchange):
        # 分开裁剪，避免高方差的点对梯度把两个全场头的更新一起缩小。
        branches = dict(local=[p for n, p in net.named_parameters() if not n.startswith('scene.')],
                        keep=list(net.scene[0].parameters()), upgrade=list(net.scene[1].parameters()))
    else:
        branches = dict(all=list(net.parameters()))
    rng = torch.Generator(device=device).manual_seed(seed)
    rotate = torch.Generator().manual_seed(seed)
    log, steps = [], 0
    for epoch in range(epochs):
        row = diagnostics(net, pool, seed)
        norms = []
        order = torch.randperm(len(samples), generator=rotate).tolist()
        for i, idx in enumerate(torch.randperm(len(pool.pairs), device=device, generator=rng).split(PAIR_BATCH)):
            sample = pool.batch(idx, order[i % len(order)])
            optimizer.zero_grad(set_to_none=True)
            tasks = losses(net, sample)
            sum(tasks.values()).backward()
            norms.append(torch.stack([torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                                      for params in branches.values()]))
            optimizer.step()
            steps += 1
        norms = torch.stack(norms)
        total = norms.norm(dim=1)
        log.append(dict(row, mean_norm=float(total.mean()), peak_norm=float(total.max()),
                        clipped=int((norms > 1).any(1).sum()), steps=len(norms),
                        branch={key: dict(mean=float(v.mean()), peak=float(v.max()), clipped=int((v > 1).sum()))
                                for key, v in zip(branches, norms.T, strict=True)}))
    net.eval()
    return dict(steps=steps, pairs=len(pool.pairs), pair_batch=PAIR_BATCH, gradients=log,
                final=diagnostics(net, pool, seed))
