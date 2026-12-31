"""G2 交替微调的场景加载、常驻数据和无更新实测。"""
from argparse import Namespace
from copy import copy, deepcopy
import gc
import hashlib
from pathlib import Path
import time

import torch

from .channel_host_memory import ChannelHost
from .context_alternation import select_parameters
from .data import read_ply
from .joint_direction_profile import resident_data
from .modular_config import ModularCodecConfig
from .modular_experiment import json_write
from .multiscene import manifest
from .optimization import preserved_rng
from .prefix_feedback import (Visit, clean_pass, high_pass, masked_inputs, primary_pass, scene_layout)
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, state_digest
from .progressive_attribute_evaluation import decode_cached, layout_for
from .progressive_attribute_experiment import cache_scene
from .semantic_attribute_codec import SemanticAttributeCodec
from .successive_multiscene_inputs import make_scene


MIB = 2**20
SCENES = ('truck', 'playroom', 'bonsai', 'drjohnson')


class Runtime:
    def __init__(self, base, scenes, out):
        self.out = out
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.host = ChannelHost(out, device=self.device)
        self.host.headroom('start')
        if self.host.photos is not None:
            # 两张卡共用主机，照片按需缓存，触及主机预留量时由 ChannelHost 统一回收。
            self.host.photos.limit = 12*1024*MIB
        path = base/'layer_03.pt'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != (base/'layer_03.sha256').read_text().split()[0]:
            raise ValueError('底座检查点哈希不匹配')
        p = torch.load(path, weights_only=True, map_location='cpu')
        self.source = plan = p['plan']
        self.hash = digest
        if (p['progress']['step'] != plan['total_updates'] or plan['total_updates'] != 57366
                or plan['channel'].get('spatial_variant') != 'split' or not plan.get('surface_consistency')
                or plan['channel'].get('joint_direction') or plan['channel']['rates'] != [0,8,24,48]):
            raise ValueError('需要已完成三档的双分支 G2 底座')
        self.settings = Namespace(**plan['settings'])
        self.settings.surface_consistency = True
        self.settings.local_response_weight = plan['local_response']['weight']
        if (self.settings.snr, self.settings.seed, self.settings.views_per_step, self.settings.trials) != (10,42,32,4):
            raise ValueError('原实验信噪比、种子或相机不匹配')
        self.scales = p['loss_scales']
        self.cal = p['progress']['wire_calibration']
        self.limit = plan['render_stability']['render_parameter_grad_limit']
        self.specs = {s['name']: s for s in manifest(scenes)}
        if [(s['name'],s['role']) for s in plan['selected_scenes']] != [
                (name,self.specs[name]['role']) for name in SCENES]:
            raise ValueError('训练与留出场景不一致')
        slot = plan['semantic_slot']
        sem = SemanticAttributeCodec(slot['arm'], ModularCodecConfig.from_dict(slot['config']))
        model = LayeredAttributeCodec(sem, LayerConfig(**plan['channel']))
        model.load_state_dict(p['state'], strict=True)
        if state_digest(sem.state_dict()) != slot['state_sha256']:
            raise ValueError('G2 的语义底座权重已改变')
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.teacher = deepcopy(self.model.semantic).eval().requires_grad_(False)
        self.scenes, self.caches = {}, {}
        print('继承 G2', digest, 'step', p['progress']['step'], 'device', torch.cuda.get_device_name(), flush=True)

    def load(self, name):
        if name in self.scenes:
            return self.scenes[name], self.caches[name]
        self.host.headroom('load:'+name, scenes=self.scenes.values())
        spec = self.specs[name]
        old = self.source['scene_records'][name]
        args = Namespace(**old, validation_views=len(old['validation_view_names']),
                         test_views=len(old['test_view_names']), net_bits_per_use=2.,
                         stream_camera_images=True, photo_pool=self.host.photos)
        scene = make_scene(spec, *read_ply(spec['ply']), self.model, args, self.out, old=old)
        if self.host.photos is not None:
            scene.reference.max_cache_bytes = self.host.reference_limit
        train = spec['role'] == 'train'
        cache = self.host.cached_scene(self.model, scene, self.source['semantic_slot'], train,
            lambda: cache_scene(self.model, scene, local_response=train, response_teacher=self.teacher))
        if train:
            resident_data({name: cache}, self.device)
        self.scenes[name], self.caches[name] = scene, cache
        print(name, 'ready', len(scene.raw), 'GPU MiB', torch.cuda.memory_allocated()//MIB, flush=True)
        return scene, cache


def measure(runtime, name, candidates, execute, reserve):
    model, device = runtime.model, runtime.device
    rows, reference = [], None
    for size in candidates:
        try:
            model.zero_grad(set_to_none=True)
            with preserved_rng(device):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                vector = execute(size)
                torch.cuda.synchronize()
                sec = time.perf_counter()-start
                peak = torch.cuda.max_memory_allocated()/MIB
                # 多段训练在各段入口独立清零计数，实测必须同时包含前面各段的峰值。
                if isinstance(vector, tuple):
                    vector, step_peak = vector
                    peak = max(peak, step_peak)
                free = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved())/MIB
                if not torch.isfinite(vector).all():
                    raise FloatingPointError(name)
                if reference is None:
                    reference = vector
                err = float((reference-vector).norm()/reference.norm().clamp_min(1.e-14))
                valid = peak+reserve < free and err < (2e-5 if name.startswith('eval') else 2e-3)
                rec = dict(groups=size, seconds=sec, peak_mib=round(peak,1), relative_l2=err, valid=valid)
        except torch.cuda.OutOfMemoryError:
            rec = dict(groups=size, valid=False, reason='CUDA OOM')
        rows.append(rec)
        print(name, rec, flush=True)
        if not rec.get('valid') and ('reason' in rec or rec['peak_mib']+reserve >= free):
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            break
    valid = [r for r in rows if r['valid']]
    if not valid:
        raise RuntimeError(f'{name} 无可用分批')
    return rows, min(valid, key=lambda x:x['seconds'])['groups']


def profile(rt, role, *, refinement=False):
    # 精修直接承接联合终点，在本卡上实测全部路径。无优化器更新。
    model, args = rt.model, rt.settings
    scene, cache = rt.load('truck')
    model.set_scene_geometry(scene.geometry)
    rt.teacher.set_scene_geometry(scene.geometry)
    views = scene.cameras[:32]
    origin = model.identity()
    n = 12
    sample = copy(scene)
    sample.groups, sample.group_ids = scene.groups[:n], scene.group_ids[:n]
    data = cache['resident_batches'][:n]
    report = dict(base=rt.hash, gpu=torch.cuda.get_device_name(), role=role,
                  views=len(views), train_batches=n, eval_batches=96, sizes={}, timings={})
    keys = ('q1','q2','q3','mixed','eval1') if role == 'control' else (
        'clean','h12','h13','h23','eval2','eval3')
    if refinement:
        keys = ('clean','q1','q2','q3','h12','h13','h23','eval1','eval2','eval3')
        report.update(refine_codec_id=origin)
        mask = scene_layout(sample, 3, 42)
    for key in keys:
        cap = 3 if key == 'mixed' else (1 if key == 'clean' else int(key[1] if key[0]=='h' else key[-1]))
        feedback = key[0]=='h'
        v = Visit(f'q{cap}' if refinement else 'joint', 'mixed' if key == 'mixed' else cap, False, cap,
                  int(key[-1]) if feedback else 0, 0)
        select_parameters(model, v.lane, v.layout)
        if feedback:
            model.semantic.semantic_decoder.requires_grad_(False)
        sample_data = data
        eval_only = key.startswith('eval')
        if eval_only:
            model.active_stage = None
            layouts = layout_for(scene, cap, 42, layers=3)[:96]
            sample_data = [x[..., :59+model.cfg.latent_dim] for x in cache['resident_batches'][:96]]
        elif key == 'mixed':
            layouts = scene_layout(sample, 3, 42)
            sample_data = masked_inputs(rt.teacher, data, layouts, 4)
        else:
            layouts = layout_for(sample, cap, 42, layers=3)

        def run(size):
            if eval_only:
                model.spatial_eval_groups = size
                return decode_cached(model, scene, sample_data, layouts, args.snr, 1042)[0]
            if key == 'clean':
                if refinement:
                    return torch.cat([x.flatten() for x in masked_inputs(rt.teacher, data, mask, size)])
                loss, _ = clean_pass(model, sample, sample_data, views, size)
            elif feedback:
                loss, _ = high_pass(model, sample, sample_data, layouts, views, size, args, v)
            else:
                loss, _ = primary_pass(model, sample, sample_data, layouts, views, size,
                                       args, rt.scales, v, 3, rt.cal, {})
            grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
            if not grad.norm() > 0:
                raise RuntimeError(f'{key} 未收到梯度')
            return torch.cat((loss.reshape(1),grad)).cpu()

        options = [16,32,48,64,96] if eval_only else [2,4,6,8,10,12]
        if key == 'clean':
            options = [4,8,12]
        if key == keys[0] or (refinement and key in ('q1', 'h12', 'eval1')):
            with preserved_rng(rt.device):
                run(options[0])
        rows, size = measure(rt, key, options, run, reserve=2048)
        report['sizes'][key] = size
        report['timings'][key] = rows
        model.zero_grad(set_to_none=True)
        json_write(rt.out/'progress.json', report)
    if origin != model.identity():
        raise RuntimeError('测速改变了模型')
    json_write(rt.out/'profile.json', report)
    print('profile complete', report['sizes'], flush=True)
    return report['sizes']


if __name__ == '__main__':
    from argparse import ArgumentParser
    from .cli import seed_all
    from .stable_raster import stable_rasterization
    parser = ArgumentParser()
    for flag in ('base','manifest','out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--role', choices=('control','feedback'), required=True)
    cfg = parser.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    seed_all(42)
    with stable_rasterization():
        runtime = Runtime(cfg.base, cfg.manifest, cfg.out)
        for scene_name in SCENES[:3]:
            runtime.load(scene_name)
        profile(runtime, cfg.role)
