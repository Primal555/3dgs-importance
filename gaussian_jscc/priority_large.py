"""多场景分配训练中，按轮安排视角、预算和噪声，并压紧换档监督。"""
import random

import torch

from .context_curve_experiment import SCENES
from .priority_panels import PANELS, VIEWS
from .priority_reallocation import train_pairs


TRAINING = ('truck', 'playroom', 'bonsai', 'counter', 'kitchen', 'room', 'garden', 'stump')
HELDOUT = ('drjohnson', 'flowers', 'treehill', 'bicycle')
# 旧三场景沿用同一组验证和测试噪声。
ORDER = SCENES + tuple(s for s in TRAINING+HELDOUT if s not in SCENES)
PERCENTS = (80, 70, 90, 60, 100)


def assignment(name, sweep, seed, record):
    """每个场景覆盖所有预算。不同轮次独立抽相机，同轮只使用互不相交的训练图。"""
    if name not in TRAINING or not 1 <= sweep <= len(PERCENTS):
        raise ValueError('训练场景或轮次无效')
    i = TRAINING.index(name)
    slot = (sweep-1)*len(TRAINING)+i
    local = seed+10000*(slot+1)
    train = record['train_view_names']
    all_names = train+record['validation_view_names']+record['test_view_names']
    if len(set(all_names)) != len(all_names) or len(train) < 4*PANELS:
        raise ValueError('相机划分有交集或训练视角过少')
    views = random.Random(local).sample(train, min(len(train), PANELS*VIEWS))
    return dict(name=name, sweep=sweep, percent=PERCENTS[(sweep-1+i) % len(PERCENTS)],
                panels=[views[j::PANELS] for j in range(PANELS)], seed=local,
                first_draw=1_800_000_000+slot*2_000_000)


def compact(x, valid, labels):
    """只存实际参与监督的特征行，含重开候选。保留原始索引供复核。"""
    p, gap, y, w = labels
    ids, inverse = torch.unique(p[:, :2], sorted=True, return_inverse=True)
    if (not len(ids) or int(ids.min()) < 0 or int(ids.max()) >= valid.numel()
            or not valid.flatten()[ids].all() or not (w > 0).all()):
        raise ValueError('监督包含无效高斯或空权重')
    pair = torch.cat((inverse, p[:, 2:]), 1)
    return dict(x=x.flatten(0, 1)[ids], ids=ids, pairs=pair, gap=gap, target=y, weight=w/w.sum())


def pool(samples, device):
    """各场景的总权重相同。给每个局部行号加场景偏移，避免不同场景串行号。"""
    offset = 0
    rows = []
    for sample in samples:
        p = sample['pairs'].clone()
        p[:, :2] += offset
        offset += len(sample['x'])
        rows.append((sample['x'], p, sample['gap'], sample['target'], sample['weight']))
    x, p, gap, y, w = [torch.cat(v).to(device) for v in zip(*rows)]
    if not all(t.isfinite().all() for t in (x, gap, y, w)):
        raise ValueError('训练样本出现非有限数值')
    return x, p, gap, y, w/w.mean()


def update(net, optimizer, samples, seed, epochs):
    # 续用 v3 的中心和方差，避免同一输入在场景切换时发生尺度漂移。
    data = pool(samples, net.radius.device)
    torch.manual_seed(seed)
    losses = train_pairs(net, optimizer, *data, epochs)
    return dict(pairs=len(data[1]), rows=len(data[0]), losses=losses,
                steps=epochs*((len(data[1])+2047)//2048))
