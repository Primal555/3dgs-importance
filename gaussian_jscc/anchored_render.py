"""在冻结的 G2 接收器上，逐档对照公共方向，按整幅渲染误差训练局部偏移。"""
import json
import time
from types import SimpleNamespace

import torch

from .anchored_direction import AnchoredDirection, paired
from .block_direction import Segment
from .codeword_sensitivity import pullback
from .coordinated_direction import FIXED
from .coordinated_objective import ANCHORED_METRICS, calibrated_gradients
from .data import Geometry
from .displacement_evaluation import restore_context
from .execution_chunks import SceneChunks
from .online_geometry_scene import Packet, decoded_scene, receiver_batches, sources
from .online_geometry_training import digest, load, read, render
from .paired_receiver import SNR, SIGMA
from .progressive_power import TRAIN, dense_segment, prefix_cue, section, transform
from .progressive_power_cache import base_state, cache_dir, frozen_prefix
from .stable_raster import stable_rasterization
from .value_experiment import save


def paired_loss(current, reference):
    """逐视角相对 MSE。公共方向较好的视角若发生退化，反向权重随误差比增加。"""
    ratio = current/reference.detach().clamp_min(1.e-12)
    return .5*(ratio.square()-1)


def paired_images(points, anchor, scene, cameras, targets):
    """逐视角释放光栅化计算图，累加同一份高斯属性的梯度。"""
    leaf = points.detach().requires_grad_()
    logs = []
    for camera in cameras:
        with torch.no_grad():
            ref = targets.get(camera, points.device)
            fixed = render(anchor, camera, scene.degree, scene.record['white_background'])
            base = (fixed-ref).square().mean()
        with torch.enable_grad():
            rgb = render(leaf, camera, scene.degree, scene.record['white_background'])
            current = (rgb-ref).square().mean()
            loss = paired_loss(current, base)
            (loss/len(cameras)).backward()
        logs.append(torch.stack((base, current.detach(), loss.detach())))
        del rgb, fixed, ref, loss, current
    stats = torch.stack(logs)
    psnr = -10*stats[:, :2].clamp_min(1.e-15).log10()
    return leaf.grad, torch.cat((stats.mean(0), psnr.mean(0), (psnr[:, 1]-psnr[:, 0]).mean()[None]))


class Replay:
    """缓存每个布局的真实收包。每次只重算随噪声和方向改变的部分。"""

    def __init__(self, record, stage, device):
        state = record['replay']
        self.stage = stage
        self.plan = record['plan']
        self.rx = SimpleNamespace(**{key: state[key].to(device) for key in ('unit', 'frame', 'gains')},
                                  power=float(state['power']))
        self.counts = state['counts'].numpy()
        self.sent, self.tiers = (state[k].to(device) for k in ('sent', 'tiers'))
        self.seg = Segment.from_packet(self.tiers, self.counts, stage)
        self.code, self.live = dense_segment(self.sent, self.seg, stage)
        self.prefix = prefix_cue(self.sent, self.seg, stage, self.live, full=True)
        if not (torch.equal(self.code.cpu(), record['code']) and torch.equal(self.live.cpu(), record['live'])):
            raise ValueError('校正阶段的增量码字或有效行与训练不符')
        self.offset = [0]+self.seg.counts.cumsum(0).cpu().tolist()
        self.decode = SceneChunks(device, 'render decode', 128, len(self.counts), True)
        self.grad = SceneChunks(device, 'render backward', 64, len(self.counts), True)

    @torch.no_grad()
    def gradients(self, attr, packet, pixel_grad):
        """重放每个接收块。每次只保留一片信道解码器和语义解码器计算图。"""
        rx = self.rx
        geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
        attr.set_scene_geometry(geom)
        sl = section(self.stage)
        active = self.tiers >= self.stage
        grad = self.sent.new_empty(len(self.seg.rows), sl.stop-sl.start)
        with self.grad.measure() as size:
            for i, batch in enumerate(receiver_batches(packet, rx, size, rx.unit)):
                a = self.offset[i*size]
                b = self.offset[min(len(self.counts), (i+1)*size)]
                if a == b:
                    continue
                rows, _, live, sample, gains, q, xyz = batch
                g = pullback(attr, sample, gains, q, xyz, live, rx, geom, pixel_grad[None, rows])
                grad[a:b] = g[active[rows], 0, sl]
        result = torch.zeros_like(self.code)
        result[self.live] = grad
        return result

    def update(self, model, public, bank, attr, scene, cameras, targets, seed):
        rx, stage = self.rx, self.stage
        sl = section(stage)
        variance = rx.power*.5
        rng = torch.Generator(device=self.sent.device).manual_seed(seed)
        with torch.no_grad():
            noise = attr.transmit(torch.zeros_like(self.sent), SNR, generator=rng)
            noise.masked_fill_(~attr.symbol_mask(self.tiers, self.sent.size(1)), 0.)
            observed = self.sent+noise
            lower = transform(observed, self.tiers, self.counts, bank, variance, len(self.counts))
            rx_prefix = prefix_cue(observed, self.seg, stage, self.live, full=True)
            eps, _ = dense_segment(noise, self.seg, stage)
            anchor_tx, _, scale = public.apply_link(self.code, self.live, self.prefix)
            anchor_rx, _, _ = public.apply_link(anchor_tx+eps, self.live, rx_prefix, variance)
            del observed, noise, anchor_tx

        residual, penalty, direction = paired(
            model, self.code, self.live, self.prefix, eps, variance, rng,
            observed_prefix=rx_prefix, noise_std=SIGMA)
        with torch.no_grad():
            packet = Packet(None, self.counts, None, self.tiers, lower, self.plan['fields']['attributes'])
            # 两次解码只替换本段，按同一大小分批。光栅化梯度只回传给当前方向。
            with self.decode.measure() as size:
                lower[self.seg.rows, sl] = anchor_rx[self.live]
                anchor = decoded_scene(attr, packet, rx, size)
                lower[self.seg.rows, sl] = (self.code+residual)[self.live]
                points = decoded_scene(attr, packet, rx, size)
            pixel_grad, scores = paired_images(points, anchor, scene, cameras, targets)
            del points, anchor, anchor_rx
            derivative = self.gradients(attr, packet, pixel_grad)
        norms = calibrated_gradients(model, residual, derivative, penalty)
        return torch.cat((scores, scale.square().mean()[None], direction, norms))


def checked_replays(out, plan, device):
    replays = {}
    for key, sha in plan['responses'].items():
        name, layout = key.split('/')
        if name not in TRAIN:
            raise ValueError('整场校正仅允许训练场景')
        path = cache_dir(out, plan['stage'], name, layout)/'response.pt'
        if digest(path) != sha:
            raise ValueError('校正阶段的响应缓存发生变化')
        record = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        p = record['plan']
        if ((name, layout) != (p['scene'], p['layout']) or not p.get('anchored')
                or p['prefix'] != plan['prefix'] or p['base'] != plan['base']):
            raise ValueError('校正阶段需要相同的前档、布局和收包')
        replays[name, layout] = Replay(record, plan['stage'], device)
    return replays


RENDER_METRICS = ('public_mse', 'learned_mse', 'paired_loss', 'public_source_db',
                  'learned_source_db', 'delta_db', 'public_scale_squared')+ANCHORED_METRICS[3:]


def refine(args, schedule):
    stage, out = args.stage, args.out
    device = torch.device(args.device)
    folder = out/f'q{stage}'/'train'
    initial = load(folder/'before_render.pt')
    plan = initial['plan']
    if (plan != read(folder/'plan.json') or not plan.get('anchored')
            or initial['step'] != plan['response_steps'] or plan['stage'] != stage):
        raise ValueError('校正起点或档位不一致')
    base, hashes = base_state(args.base, stage)
    bank, ids = frozen_prefix(out, hashes, stage-1, device, coordinated=True, partial=True, anchored=True)
    if plan['prefix'] != ids or plan['base'] != hashes:
        raise ValueError('校正前档或底座发生变化')
    records = {name: dict(base['plan']['scene_records'][name],
                          ply_sha256=read(cache_dir(out, stage, name, 'uniform')/'plan.json')['ply'])
               for name in TRAIN}
    attr = restore_context(base, records, device, through=stage)
    scenes = {x.name: x for x in sources(args.manifest, args.root, records)}
    replays = checked_replays(out, plan, device)
    views = {}
    for name in TRAIN:
        names = replays[name, 'uniform'].plan['training_views']
        if (names != replays[name, 'mixed'].plan['training_views']
                or not set(names).issubset(scenes[name].record['train_view_names'])
                or set(names).intersection(replays[name, 'uniform'].plan['views'])):
            raise ValueError('只能使用同一批独立的训练相机')
        views[name] = scenes[name].views(selected=names)
    model = AnchoredDirection(stage).to(device)
    model.load_state_dict(initial['model'])
    public = AnchoredDirection(stage, model.basis.detach().cpu(), public=True).to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=plan['render_lr'], weight_decay=.001, fused=device.type == 'cuda')
    latest = folder/'render_latest.pt'
    start = plan['response_steps']
    if latest.exists():
        state = load(latest)
        if state['plan'] != plan or not start < state['step'] <= plan['steps']:
            raise ValueError('渲染续训身份错误')
        start = state['step']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
    t0 = time.monotonic()
    with stable_rasterization(512*2**20):
        for i in range(start, plan['steps']):
            j = i-plan['response_steps']
            key = schedule(j)
            name, layout = key
            replay = replays[key]
            lookup, targets = views[name]
            seed = 93700000+stage*100000+plan['seed']+j
            agenda = replay.plan['training_views']
            order = torch.randperm(len(agenda), generator=torch.Generator().manual_seed(seed))
            selected = [agenda[k] for k in order[:plan['render_views']].tolist()]
            cameras = [lookup[k] for k in selected]
            if seed in replay.plan['draws']:
                raise ValueError('渲染训练噪声与验证重合')
            opt.zero_grad(set_to_none=True)
            while True:
                try:
                    metrics = replay.update(model, public, bank, attr, scenes[name], cameras, targets, seed)
                    break
                except torch.cuda.OutOfMemoryError:
                    if max(replay.grad.size, replay.decode.size) == 1:
                        raise
                    for op in (replay.grad, replay.decode):
                        op.measuring = False
                        op.size = max(1, op.size//2)
                    print('retry render', key, seed, replay.decode.size, replay.grad.size, flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if not torch.isfinite(metrics).all():
                raise FloatingPointError(f'渲染校正第 {j+1} 步出现非有限值')
            opt.step()
            item = dict(step=i+1, render_step=j+1, scene=name, layout=layout, views=selected, seed=seed,
                        seconds=time.monotonic()-t0, decode=replay.decode.size, backward=replay.grad.size,
                        **dict(zip(RENDER_METRICS, metrics.tolist(), strict=True)))
            with (folder/f'render_from_{start:06}.jsonl').open('a', encoding='utf-8') as fp:
                fp.write(json.dumps(item, allow_nan=False)+'\n')
            print('render', i+1, name, layout, item['delta_db'], item['seconds'], flush=True)
            save(latest, dict(step=i+1, plan=plan, model=model.state_dict(), optimizer=opt.state_dict()))
    save(folder/'final.pt', dict(plan=plan, step=plan['steps'], model=model.state_dict(), training_ratio=FIXED))
