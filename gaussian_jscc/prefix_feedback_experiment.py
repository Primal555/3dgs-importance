"""同起点、相机、噪声、混档布局的一轮 G2 交替更新，比较高档反馈。"""
from argparse import ArgumentParser
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
from statistics import fmean
import time

import torch

from .attribute_context_layout import masked_batch, scene_layout
from .cli import seed_all
from .context_alternation import select_parameters
from .modular_experiment import json_write
from .optimization import preserved_rng
from .prefix_feedback import RATIO, schedule, step_gradients
from .prefix_feedback_runtime import Runtime, SCENES
from .progressive_attribute_evaluation import decode_cached, layout_for
from .refinement_views import RefinementViewCycle
from .render_validation import append_json
from .rendering import render
from .stable_raster import stable_rasterization, window_splits


ENDS = {1800:'joint', 2361:'q1', 2922:'q2', 3483:'q3'}
CHECKS = (72, 750, 1500, *ENDS)
ROLES = ('control', 'feedback')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sizes_from(root, digest):
    sizes = {}
    for role in ROLES:
        p = read(root/('profile_'+role)/'profile.json')
        if p['base'] != digest or p['role'] != role:
            raise ValueError('分批实测底座或卡分工不同')
        sizes.update(p['sizes'])
    return sizes


def windows(scenes, visits, cfg):
    cycles = {}
    for v in visits:
        scene = scenes[SCENES[v.scene]]
        key = ('tier_refine' + ('_finite_noiseless' if v.finite else '')) if v.lane == 'joint' else v.lane
        if (scene.name, key) not in cycles:
            names = [str(c.image_name) for c in scene.cameras]
            cyc = RefinementViewCycle(names, cfg.seed, scene.name, key if v.lane == 'joint' else 'tier_refine')
            if v.lane != 'joint':
                for _ in range((v.cap-1)*250):
                    cyc.next(cfg.views_per_step)
            cycles[scene.name, key] = cyc
        yield cycles[scene.name, key].next(cfg.views_per_step)


def prepare_plan(rt, role, visits, ids, sizes):
    digest = hashlib.sha256()
    for i, (v, indices) in enumerate(zip(visits, ids, strict=True), 1):
        scene = rt.scenes[SCENES[v.scene]]
        views = [str(scene.cameras[j].image_name) for j in indices]
        digest.update(json.dumps([i,asdict(v),views], sort_keys=True).encode())
    return dict(version='g2_prefix_feedback_v1', role=role, source_sha256=rt.hash,
                source_step=rt.source['total_updates'], training_scenes=SCENES[:3], heldout=SCENES[-1],
                sizes=dict(sizes), settings=vars(rt.settings), channel=rt.source['channel'],
                semantic_slot=rt.source['semantic_slot'], rotation_sha256=digest.hexdigest(),
                noise='seed + 1000003 * update, matching original batch shapes and low-tier dropout',
                layout='seed + 1009 * update, extend current top tier only',
                upper='q1 alternates q2/q3 per scene and path, q2 to q3, no upper on full mixed or q3',
                gradient_ratio=RATIO if role=='feedback' else 0., upper_target='source render MSE + SSIM/3',
                ownership='low channel only for upper gradient, semantic decoder only on main joint updates',
                lanes=ENDS, total_updates=len(visits), checks=CHECKS, grad_limit=rt.limit,
                wire_and_surface={k:{key:val[key] for key in ('weight','surface_weight')} for k,val in rt.cal.items()},
                mixed_surface='highest active tier', clean_photo_weight=1., finite_anchor_weight=.02,
                validation='fixed XYZ16 and scales, paired attribute AWGN, no side-link claim')


@torch.no_grad()
def score(raw, cameras, scene, device):
    values = []
    raw = raw.to(device)
    for camera in cameras:
        image = render(raw, camera, scene.degree, scene.white_background)
        targets = scene.reference.get(camera, device), camera.original_image[:3].to(device)
        values.append(torch.stack([(image-y).square().mean() for y in targets]))
    psnr = (-10*torch.stack(values).clamp_min(1.e-12).log10()).cpu()
    if not torch.isfinite(psnr).all():
        raise FloatingPointError('非有限渲染指标')
    return dict(source_psnr=float(psnr[:,0].double().mean()), photo_psnr=float(psnr[:,1].double().mean()),
                per_view_source_photo=psnr.tolist())


@torch.no_grad()
def evaluate_scene(rt, name, sizes, label, scope):
    scene, cache = rt.load(name)
    model = rt.model.eval()
    model.set_scene_geometry(scene.geometry)
    folder = rt.out/'evaluation'/label/name
    cameras = scene.val_cameras if scope=='validation' else scene.test_cameras
    if not cameras:
        raise ValueError('留出场景仅可使用测试视角')
    identity = model.identity()
    cfg = rt.settings
    if (folder/'summary.json').exists():
        if read(folder/'summary.json')['codec_id'] != identity:
            raise ValueError('验收存档与模型不一致')
        return
    rows = []
    base = cache['batches']
    if 'resident_batches' in cache:
        base = [x[..., :59+model.cfg.latent_dim] for x in cache['resident_batches']]
    for tier in (0,1,2,3,'mixed'):
        data = base
        if tier == 'mixed':
            layouts = scene_layout(scene,3,cfg.seed+700001)
            data = [masked_batch(model,d,q) for d,q in zip(base,layouts)]
        else:
            layouts = layout_for(scene,max(1,tier),cfg.seed+700001,layers=3)
        cap = 3 if tier=='mixed' else max(tier,1)
        model.spatial_eval_groups = sizes[f'eval{cap}']
        if tier == 'mixed':
            model.spatial_eval_groups = min(model.spatial_eval_groups, sizes['eval2'])
        paths = ('clean',) if not tier else ('finite_noiseless','awgn')
        for path in paths:
            scores = []
            for trial in range(cfg.trials if path=='awgn' else 1):
                seed = cfg.seed + 1000 + trial
                raw, diag = decode_cached(model, scene, data, layouts, cfg.snr, seed,
                    noiseless=path=='finite_noiseless', clean=path=='clean')
                quality = score(raw,cameras,scene,rt.device)
                scores.append(quality['photo_psnr'])
                rows.append(dict(layer=tier or 'semantic',path=path,trial=trial,seed=seed,
                                 diagnostics=diag,**quality))
                del raw
            print('validation',label,name,tier,path,'photo',round(fmean(scores),4),flush=True)
    json_write(folder/'summary.json',dict(codec_id=identity,scope=scope,views=[str(c.image_name) for c in cameras],
                                          rows=rows))


def evaluate(rt, step, role, sizes, base):
    # 起点只重放一次。延迟到第一次监控，先让两张卡核验最初的实际更新。
    model, device = rt.model, rt.device
    with preserved_rng(device):
        if role=='control' and step==CHECKS[0]:
            state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
            try:
                model.load_state_dict(torch.load(base/'layer_03.pt',weights_only=True,map_location='cpu')['state'])
                for name in SCENES[:3]:
                    evaluate_scene(rt,name,sizes,'start','validation')
            finally:
                model.load_state_dict(state)
        for name in SCENES[:3]:
            evaluate_scene(rt,name,sizes,f'step_{step:06d}','validation')
        if step==max(ENDS):
            for name in SCENES:
                evaluate_scene(rt,name,sizes,'test','test')
    json_write(rt.out/'evaluation'/f'{step:06d}.done',dict(step=step,codec_id=model.identity()))


def optimizer(model, lane, args):
    select_parameters(model,lane,'mixed' if lane=='joint' else int(lane[1:]))
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.render_lr)


def retry_smaller(rt, sizes, keys, fn):
    """仅在更新前重放，保持噪声、视角和原批次的归约权重。"""
    while True:
        try:
            with preserved_rng(rt.device):
                return fn()
        except torch.cuda.OutOfMemoryError:
            before = {k:sizes[k] for k in keys if sizes[k] > 1}
            if not before:
                raise
        rt.model.zero_grad(set_to_none=True)
        rt.host.release(rt.scenes.values())
        for cache in rt.caches.values():
            for k in list(cache):
                if isinstance(k,tuple) and k[0]=='g2':
                    del cache[k]
        gc.collect()
        torch.cuda.empty_cache()
        for key, n in before.items():
            sizes[key] = max(n//2, 1)
        print('CUDA OOM，按原随机序列重新分批', before, '->', sizes, flush=True)
        json_write(rt.out/'runtime_sizes.json',dict(reason='CUDA OOM',sizes=sizes))


def save(rt, plan, step, opt, lane):
    target = rt.out/'checkpoints'
    def publish(path):
        tmp = path.with_suffix('.tmp')
        torch.save(dict(plan=plan, state=rt.model.state_dict(), step=step, lane=lane,
                        optimizer=opt.state_dict()),tmp)
        tmp.replace(path)
    publish(target/'latest.pt')
    if step in CHECKS:
        publish(target/f'step_{step:06d}.pt')


def fork_refinement(rt, path, codec_id, visits, ids):
    """从已验证的普通联合终点分支，保留原始场景、视角、随机数和全局步号。"""
    from .conditional_delivery_experiment import PairedCodec, verify_noise
    parent = torch.load(path, map_location='cpu', weights_only=True)
    step = parent['step']
    if step != 1800 or parent['lane'] != 'joint' or visits[step].lane != 'q1':
        raise ValueError('精修需要第 1800 步的联合终点')
    expected = prepare_plan(rt, 'control', visits, ids, parent['plan']['sizes'])
    if json.loads(json.dumps(parent['plan'])) != json.loads(json.dumps(expected)):
        raise ValueError('起点与普通联合组的底座、训练计划或轮换不匹配')
    with preserved_rng(rt.device):
        model = PairedCodec(rt.model.semantic, rt.model.layer_config)
        model.load_state_dict(parent['state'], strict=True)
        rt.model = model.to(rt.device).eval().requires_grad_(False)
    if rt.model.identity() != codec_id:
        raise ValueError('精修起点与联合组验证权重不匹配')
    return dict(refine_from_step=step, refine_from_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                refine_codec_id=codec_id, reference_noise_sha256=verify_noise(rt.device),
                feedback_start=step+1, refinement_updates=len(visits)-step)


def train(rt, cfg):
    role, args = cfg.role, rt.settings
    for name in SCENES[:3]:
        rt.load(name)
    visits = schedule()
    ids = list(windows(rt.scenes, visits, args))
    origin, lineage = 0, {}
    if getattr(cfg, 'refine_from', None):
        if role != 'feedback' or not cfg.refine_codec_id:
            raise ValueError('独立精修需要指定 feedback 和起点验证权重摘要')
        lineage = fork_refinement(rt, cfg.refine_from, cfg.refine_codec_id, visits, ids)
        origin = lineage['refine_from_step']
        print('继承普通联合终点', lineage, flush=True)
        path = rt.out/'profile.json'
        report = read(path) if path.exists() else {}
        if (report.get('refine_codec_id'), report.get('gpu')) == (cfg.refine_codec_id, torch.cuda.get_device_name()):
            sizes = report['sizes']
        else:
            from .prefix_feedback_runtime import profile
            with preserved_rng(rt.device):
                sizes = profile(rt, role, refinement=True)
            gc.collect()
            torch.cuda.empty_cache()
    else:
        sizes = sizes_from(cfg.out, rt.hash)
    model = rt.model
    plan = prepare_plan(rt, role, visits, ids, sizes)
    plan.update(lineage)
    planpath = rt.out/'plan.json'
    if planpath.exists() and read(planpath) != json.loads(json.dumps(plan)):
        raise ValueError('续训计划不匹配')
    json_write(planpath,plan)
    if (rt.out/'runtime_sizes.json').exists():
        sizes = read(rt.out/'runtime_sizes.json')['sizes']
    print(role,'schedule',plan['rotation_sha256'],'groups',sizes,flush=True)
    log = rt.out/'metrics/loss.jsonl'
    latest = rt.out/'checkpoints/latest.pt'
    for folder in (log.parent,latest.parent):
        folder.mkdir(exist_ok=True)
    start, lane = origin, None
    if latest.exists():
        p = torch.load(latest,map_location='cpu',weights_only=True)
        if p['plan'] != plan:
            raise ValueError('续训检查点与运行配置不匹配')
        model.load_state_dict(p['state'])
        start, lane = p['step'], p['lane']
        opt = optimizer(model,lane,args)
        opt.load_state_dict(p['optimizer'])
        del p
    if log.exists() or start > origin:
        lines = log.read_text().splitlines()[:start-origin]
        if len(lines)!=start-origin or any(json.loads(row)['step']!=i for i,row in enumerate(lines, origin+1)):
            raise ValueError('训练记录与存档步数不一致')
        tmp = log.with_suffix('.tmp')
        tmp.write_text(''.join(line+'\n' for line in lines))
        tmp.replace(log)
    if start > origin and start in CHECKS and not (rt.out/'evaluation'/f'{start:06d}.done').exists():
        retry_smaller(rt,sizes,['eval1','eval2','eval3'],lambda: evaluate(rt,start,role,sizes,cfg.base))
    for step in range(start+1,len(visits)+1):
        v = visits[step-1]
        name = SCENES[v.scene]
        scene, cache = rt.load(name)
        cameras = [scene.cameras[i] for i in ids[step-1]]
        if lane != v.lane:
            lane = v.lane
            opt = optimizer(model,lane,args)
        if step==origin+1 or step%5==0:
            rt.host.headroom('train',step,rt.scenes.values())
        seed = args.seed+1000003*step
        seed_all(seed)
        start_time = time.perf_counter()
        splits = window_splits.get()
        keys = ['mixed' if v.lane=='joint' and v.layout=='mixed' else f'q{v.cap}']
        if v.lane=='joint' or v.layout=='mixed':
            keys.append('clean')
        if role=='feedback' and v.upper:
            keys.append(f'h{v.cap}{v.upper}')
        loss, stats = retry_smaller(rt,sizes,keys,lambda: step_gradients(
            model,rt.teacher,scene,cache,cameras,args,rt.scales,rt.cal,v,step,sizes,role=='feedback'))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),rt.limit,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        sec = time.perf_counter()-start_time
        peak = max(s.get('peak_allocated_mib',0) for s in (
            stats,stats.get('feedback',{}).get('stats',{}),stats.get('clean_stats',{})))
        append_json(log,dict(step=step,visit=asdict(v),scene=name,noise_seed=seed,
            views=[str(c.image_name) for c in cameras],main_loss=loss,seconds=sec,grad_norm=float(norm),
            groups={k:sizes[k] for k in keys},
            clipped=bool(norm>rt.limit),raster_splits=window_splits.get()-splits,peak_mib=peak,**stats))
        ratio = stats.get('feedback',{}).get('actual_ratio')
        print(step,lane,name,v.layout,'finite' if v.finite else 'awgn',f'main={loss:.7g}',
              'feedback',None if ratio is None else round(ratio,5),
              f'grad={float(norm):.5f} peak={peak:.0f} MiB {sec:.2f}s',flush=True)
        if step in CHECKS or step%25==0 or step==origin+1:
            save(rt,plan,step,opt,lane)
        if step in CHECKS:
            model.zero_grad(set_to_none=True)
            rt.host.headroom('validate',step,rt.scenes.values())
            retry_smaller(rt,sizes,['eval1','eval2','eval3'],lambda: evaluate(rt,step,role,sizes,cfg.base))
    json_write(rt.out/'complete.json',dict(step=len(visits),role=role,codec_id=model.identity()))


def main():
    parser = ArgumentParser()
    for flag in ('base','manifest','out'):
        parser.add_argument('--'+flag,type=Path,required=True)
    parser.add_argument('--role',choices=ROLES,required=True)
    parser.add_argument('--refine-from', type=Path)
    parser.add_argument('--refine-codec-id')
    cfg = parser.parse_args()
    folder = cfg.out/cfg.role
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    seed_all(42)
    with stable_rasterization():
        rt = Runtime(cfg.base,cfg.manifest,folder)
        train(rt,cfg)


if __name__ == '__main__':
    main()
