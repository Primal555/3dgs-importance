"""三个场景、五档预算的成组渲染记录。只读取训练集干预，按场景和预算逐项更新。"""
import math
from statistics import median

import torch

from .online_geometry_training import digest, load, read
from .priority_exchange import ExchangePolicy, SeparatedExchange


NAMES = ('keep_forward', 'keep_reverse', 'upgrade_forward', 'upgrade_reverse', 'linked')
UNITS = (40, 40, 48, 48, 24)


def effects(probes, uses):
    """把相同预算下的失真变化换算为每转移 1% 预算带来的相对改善。"""
    if [p['name'] for p in probes] != list(NAMES) or uses <= 0:
        raise ValueError('需要保持预算的五组干预')
    if any(probes[j]['groups'] != probes[j+1]['groups'] for j in (0, 2)):
        raise ValueError('正反方向的交换次数不同')
    before = torch.tensor(probes[0]['before'], dtype=torch.double)
    if before.shape != (3, 4, 3):
        raise ValueError('缺少三组相机或四次噪声')
    weights = before.new_tensor([1., 1/3, 1.])
    distortion = float((before @ weights).mean())
    if not math.isfinite(distortion) or distortion <= 0:
        raise ValueError('原名单失真无效')
    gain = []
    for row, units in zip(probes, UNITS, strict=True):
        if (row['before'] != probes[0]['before'] or sum(row['fields'].values()) != uses
                or row['groups'] < 1 or not 0 <= row['confidence'] <= 1):
            raise ValueError('交换没有共享同一份起点或开销')
        delta = (before-before.new_tensor(row['after'])) @ weights
        if not math.isclose(float(delta.mean()), row['gain'], abs_tol=1.e-12):
            raise ValueError('实测收益与渲染分量不符')
        gain.append(row['gain']*uses/(distortion*row['groups']*units))
    # 只有优于不动的方向才竞争资源。两边均受损时保持采集时的全场偏好。
    margins, confidence = [], []
    for i in (0, 2):
        a, b = gain[i:i+2]
        margins.append(max(a, 0.)-max(b, 0.))
        confidence.append(probes[i+int(b > a)]['confidence'])
    # 同块换人的反向操作没有实测值。直接比较这份名单与不动。
    return margins+[gain[4]], confidence+[probes[4]['confidence']]


def inspect_archive(root, plan):
    old = read(root/'plan.json')
    for key in ('version', 'schedule', 'protection', 'geometry', 'ply', 'snr_db', 'seed', 'radius',
                'passes', 'train', 'heldout', 'budgets', 'trials', 'noise_batch', 'objective', 'cost'):
        if old[key] != plan[key]:
            raise ValueError(f'历史训练协议不同，拒绝复用 {key}')
    records, values = {}, []
    for i, tasks in enumerate(plan['schedule'], 1):
        parent = plan['protection']['prior'] if i == 1 else digest(root/f'round_{i-1:02}'/'model.pt')
        for task in tasks:
            path = root/f'round_{i:02}'/task['name']
            layout = read(path/'layout.json')
            if (layout['task'] != task or layout['parent'] != parent
                    or layout['ply'] != plan['ply'][task['name']] or layout['protection'] != plan['protection']):
                raise ValueError('历史场景、模型或采样条件不匹配')
            values.append(effects(read(path/'probes.json'), layout['uses'])[0])
            records[f"{task['name']}_b{task['percent']}"] = dict(
                samples=digest(path/'samples.pt'), probes=digest(path/'probes.json'),
                layout=digest(path/'layout.json'), parent=parent)
    if len(records) != len(plan['train'])*len(plan['budgets']):
        raise ValueError('训练记录未覆盖全部场景及预算')
    # 每一类动作共享跨场景和预算的固定尺度，禁止逐份样本除以自身收益。
    scale = [median(map(abs, v)) or max(map(abs, v)) or 1. for v in zip(*values)]
    return dict(records=records, scale=scale)


@torch.no_grad()
def linked_origin(net, sample):
    if net is None:
        return 0.
    # 同块、同增量的正负权重严格抵消，整场平移与区域平移都不影响该差值。
    item = sample['portfolios'][-1]
    device = net.radius.device
    ids = item['rows']
    score = net(sample['x'][ids].to(device), sample['block'][ids].to(device),
                sample['summary'].to(device), sample['mass'].to(device))
    return float((score.gather(1, item['k'].to(device)[:, None])[:, 0]*item['coeff'].to(device)).sum())


def calibrate(row, layout, probes, scale, net):
    if any(row['check'][k] != layout[k] for k in ('task', 'ply', 'protection', 'parent')):
        raise ValueError('点对样本与实测起点不匹配')
    sample = row['sample']
    if sample['name'] != layout['task']['name'] or layout['uses'] > layout['cap']:
        raise ValueError('场景错配或超预算')
    for a, b in zip(sample['portfolios'], probes, strict=True):
        if a['gain'] != b['gain'] or a['task'] != b['name'].split('_')[0] or a['confidence'] != b['confidence']:
            raise ValueError('报价动作与实测反馈错位')
    margin, confidence = effects(probes, layout['uses'])
    if net is None:
        if any(layout['mean_price_change']):
            raise ValueError('首轮应与冻结先验一致')
        base = [0., 0., 0.]
    else:
        a, b, c = [v/float(net.radius) for v in layout['mean_price_change']]
        base = [a-.4*b-.6*c, b-c, linked_origin(net, sample)]
    # 目标是相对采集报价的有界变化。零改善或低置信度对应原位保持。
    target = [x+w*v/(abs(v)+s) for x, v, s, w in zip(base, margin, scale, confidence, strict=True)]
    target[:2] = [min(1., max(-1., v)) for v in target[:2]]
    name = f"{sample['name']}_b{layout['task']['percent']}"
    return dict(sample, name=name, feedback=dict(base=base, margin=margin, confidence=confidence,
                                                 target=target, tiers=layout['tiers']))


class Replay:
    """每个场景预算只保留最近一次反馈，续训时按相同顺序复原。"""
    def __init__(self, archive, out, plan, dim, device):
        self.archive, self.out, self.plan = archive, out, plan
        self.dim, self.device = dim, device
        self.samples = {}

    def refresh(self, sweep):
        # 首轮的两个模型在先验处均为零修正，直接复用原版的首轮真实渲染。
        for i, tasks in enumerate(self.plan['schedule'], 1):
            old = i == 1 or i > sweep
            root = self.archive if old else self.out
            source = (root, i)
            if all(self.samples.get((t['name'], t['percent']), (None,))[0] == source for t in tasks):
                continue
            parent = self.plan['protection']['prior']
            net = None
            if i > 1:
                model = root/f'round_{i-1:02}'/'model.pt'
                parent = digest(model)
                cls = ExchangePolicy if old else SeparatedExchange
                with torch.random.fork_rng(devices=[]):
                    net = cls(self.dim, self.plan['radius'])
                net.load_state_dict(load(model)['state'])
                net.to(self.device).eval()
            for task in tasks:
                path = root/f"round_{i:02}"/task['name']
                layout = read(path/'layout.json')
                if (layout['parent'] != parent or layout['task'] != task
                        or layout['protection'] != self.plan['protection']
                        or layout['ply'] != self.plan['ply'][task['name']]):
                    raise ValueError('实测训练记录与父模型、场景或条件不符')
                item = calibrate(load(path/'samples.pt'), layout, read(path/'probes.json'),
                                 self.plan['replay']['scale'], net)
                item['feedback'].update(source_round=i, archived=old)
                self.samples[task['name'], task['percent']] = source, item
        return [self.samples[name, b][1] for name in self.plan['train'] for b in self.plan['budgets']]
