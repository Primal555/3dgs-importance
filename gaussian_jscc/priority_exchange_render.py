"""冻结三档收发，逐整场名单测量跨档资源交换的真实失真。"""
import torch

from .budgeted_allocation_evaluation import tier_hash
from .context_keep_experiment import photo
from .priority_cache import RenderTargets, SenderCache
from .priority_interventions import record
from .priority_panels import DRAWS, PANELS
from .priority_portfolios import evidence
from .value_feedback import draw_image


class PairedPackets:
    """属性噪声按原始行寻址，坐标各层按子树首叶、增益按原块和层寻址。"""
    def __init__(self, scene, bundle, base, fields, batch, limit):
        model, attr, config, objective = bundle[:4]
        self.scene, self.model, self.objective = scene, model, objective
        self.base = base
        self.cache = SenderCache(scene, attr, batch, config, fields, base, limit)
        self.direct = []
        self.append(base, fields)

    def append(self, layout, fields):
        unchanged = self.direct and torch.equal(layout > 0, self.base > 0)
        clean = self.cache.append(layout, clean=not unchanged, fields=fields)
        if clean is not None and torch.cuda.memory_allocated() > self.cache.limit:
            clean = clean.cpu()
        self.direct.append(clean)

    def targets(self, names):
        if not names or not set(names).issubset(self.scene.record['train_view_names']):
            raise ValueError('训练换档探针仅允许训练相机')
        lookup, ref = self.scene.views(selected=names)
        cams = [lookup[n] for n in names]
        self.cams = cams
        self.ref = RenderTargets(cams, ref, self.cache.device, self.objective, self.cache.limit)
        self.photo_errors = {}

    def measure(self, index):
        i = 0 if self.direct[index] is None else index
        if i not in self.photo_errors:
            direct = self.direct[i].to(self.cache.device, non_blocking=True)
            errors = [(draw_image(direct, cam, self.ref).double()-photo(cam, direct.device).double())
                      .square().mean() for cam in self.cams]
            self.photo_errors[i] = torch.stack(errors).mean()
            del direct
        received = self.cache.receive(self.model, index)
        stats = [self.ref.components(draw_image(received, cam, self.ref), self.ref.get(cam, received.device))
                 for cam in self.cams]
        return torch.cat((torch.stack(stats).mean(0), self.photo_errors[i].view(1)))


@torch.no_grad()
def render_proposals(scene, bundle, q, fields, options, feedback, batch, limit, folder):
    """缓存每轮实发和统计，不为重复噪声重算干净图。按相机组、试次分别续跑。"""
    items = [(o.name, o.layout, o.fields(scene, fields)) for o in options]
    items.insert(0, ('reference', q, fields))
    meta = [dict(name=name, layout=tier_hash(layout), fields=cost) for name, layout, cost in items]
    replay = None
    samples = []
    for v, names in enumerate(feedback['views']):
        prepared = False
        for j in range(DRAWS):
            draw = feedback['first_draw']+8192*(v*DRAWS+j)

            def measure():
                nonlocal replay, prepared
                if replay is None:
                    replay = PairedPackets(scene, bundle, q, fields, batch, limit)
                    for _, layout, cost in items[1:]:
                        replay.append(layout, cost)
                if not prepared:
                    replay.targets(names)
                    prepared = True
                replay.cache.start_draw(draw)
                return torch.stack([replay.measure(i) for i in range(len(items))])

            samples.append(record(folder/f'exchange_{v}_{j}.pt', dict(layouts=meta, views=names, draw=draw),
                                  (len(items), 3), measure))
        if replay is not None:
            del replay.ref, replay.cams
        print(scene.name, 'exchange panel', v+1, 'layouts', len(items), flush=True)
    values = torch.stack(samples).view(PANELS, DRAWS, len(items), 3)
    return [dict(evidence(o, values[:, :, 0], values[:, :, i]), **meta[i])
            for i, o in enumerate(options, 1)]
