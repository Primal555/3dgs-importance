"""空间信道训练的主机内存管理。运行时选项不参与模型、试次或训练计划的标识。"""
from collections import OrderedDict
from contextlib import contextmanager
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import torch


MIB = 2**20


class PhotoPool:
    """跨场景共享一个有容量上限的 CPU 照片缓存，键为原文件及其目标分辨率。"""
    def __init__(self, limit=256*MIB):
        self.limit = limit
        self.images = OrderedDict()
        self.used = 0

    def get(self, path, size):
        key = (path, size)
        if key in self.images:
            self.images.move_to_end(key)
            return self.images[key]
        from PIL import Image
        from utils.general_utils import PILtoTorch
        with Image.open(path) as im:
            rgb = PILtoTorch(im, size)[:3].clamp(0., 1.)
        size_bytes = rgb.numel()*rgb.element_size()
        if size_bytes <= self.limit:
            while self.used + size_bytes > self.limit:
                _, old = self.images.popitem(last=False)
                self.used -= old.numel()*old.element_size()
            self.used += size_bytes
            self.images[key] = rgb
        return rgb

    def clear(self):
        self.images.clear()
        self.used = 0


class PhotoCamera:
    """保留原相机矩阵和标识。仅对直接读取的 COLMAP RGB 照片按需解码。"""
    def __init__(self, camera, path, pool):
        self.camera = camera
        self.path = path
        self.pool = pool
        self.size = (camera.image_width, camera.image_height)
        camera.original_image = None

    def __getattr__(self, name):
        return getattr(self.camera, name)

    @property
    def original_image(self):
        return self.pool.get(self.path, self.size)


def proc_memory():
    """以 MiB 记录实际驻留、峰值和主机余量。PSS 按比例计入进程间共享页。"""
    out = {}
    for file, names in (('/proc/meminfo', ('MemAvailable', 'SwapFree')),
                        ('/proc/self/status', ('VmRSS', 'VmHWM', 'RssAnon')),
                        ('/proc/self/smaps_rollup', ('Pss',))):
        try:
            with open(file) as stream:
                for line in stream:
                    key, _, rest = line.partition(':')
                    if key in names:
                        out[key] = int(rest.split()[0])//1024
        except OSError:
            pass
    return out


@contextmanager
def exclusive(path):
    import fcntl
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def trim_host():
    gc.collect()
    if sys.platform == 'linux':
        trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
        if trim is not None:
            trim(0)


class ChannelHost:
    def __init__(self, out):
        folder = os.environ.get('GS_CHANNEL_HOST_DIR')
        self.directory = Path(folder).resolve() if folder else None
        self.out = out
        self.photos = None
        if self.directory:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.photos = PhotoPool()
            self.reserve = int(os.environ.get('GS_CHANNEL_RESERVE_MIB', '24576'))
            self.reference_limit = int(os.environ.get('GS_CHANNEL_REFERENCE_MIB', '384'))*MIB
            if min(self.reserve, self.reference_limit) < 0:
                raise ValueError('主机预留内存和参考图缓存上限必须为非负数')

    def record(self, event, step=None):
        if not self.directory:
            return {}
        values = proc_memory()
        data = dict(timestamp=time.time(), pid=os.getpid(), step=step, event=event, **values)
        with (self.out/'host_memory.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(data)+'\n')
        return values

    def headroom(self, event, step=None, scenes=()):
        if not self.directory:
            return
        values = self.record(event, step)
        if values.get('MemAvailable', self.reserve) < self.reserve:
            self.release(scenes)
            print(f'主机可用内存不足 {self.reserve} MiB，释放可重建缓存，等待恢复', flush=True)
            while self.record('waiting_memory', step).get('MemAvailable', self.reserve) < self.reserve:
                time.sleep(15)

    def release(self, scenes):
        if not self.directory:
            return
        self.photos.clear()
        for scene in scenes:
            ref = scene.reference
            ref.cache.clear()
            ref.cached_bytes = 0
            if hasattr(scene, '_semantic_render_geometry'):
                del scene._semantic_render_geometry
        trim_host()

    @contextmanager
    def validation(self, label, step, scenes):
        if not self.directory:
            yield
            return
        self.release(scenes)
        self.record('queue:'+label, step)
        print(f'等待整场验证时隙 {label}', flush=True)
        with exclusive(self.directory/'validation.lock'):
            self.headroom('begin:'+label, step)
            print(f'进入整场验证 {label}', flush=True)
            try:
                yield
            finally:
                self.release(scenes)
                self.record('end:'+label, step)

    def cached_scene(self, model, scene, slot, local_response, build):
        """每个冻结语义版本和场景仅发布一份 CPU 张量。读者以私有写时复制方式映射。"""
        if not self.directory:
            return build()
        model.eval()
        model.set_scene_geometry(scene.geometry)
        device = next(model.parameters()).device
        contract = dict(version=1, semantic=slot['state_sha256'], config=slot['config'], arm=slot['arm'],
                        scene=scene.record['fingerprint'], geometry=scene.record['geometry'],
                        blocks=scene.record['blocks_per_batch'], response=local_response,
                        torch=str(torch.__version__), device=device.type)
        if device.type == 'cuda':
            contract.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                            tf32=torch.backends.cuda.matmul.allow_tf32)
        digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode())
        digest.update(scene.order.numpy().tobytes())
        key = digest.hexdigest()
        path = self.directory/f'frozen-{key}.pt'
        with exclusive(path.with_suffix('.lock')):
            if not path.exists():
                print(f'创建冻结语义共享缓存 {scene.name} {key[:12]}', flush=True)
                batch = build()
                with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as f:
                    tmp = Path(f.name)
                try:
                    torch.save(dict(key=key, batches=batch['training_batches']), tmp)
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
                del batch
                trim_host()
        obj = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        tensors = obj['batches']
        width = 59 + model.cfg.latent_dim
        if obj['key'] != key or len(tensors) != len(scene.group_ids) or any(
                t.shape != (*ids.shape, width + (59 if local_response else 0)) or t.dtype != torch.float32
                for t, ids in zip(tensors, scene.group_ids)):
            raise ValueError(f'冻结语义共享缓存不匹配 {path}')
        print(f'映射冻结语义共享缓存 {scene.name} {key[:12]}', flush=True)
        blocks = [data[i, :n] for data, ids in zip(tensors, scene.group_ids)
                  for i, n in enumerate((ids >= 0).sum(1).tolist())]
        return dict(batches=[t[..., :width] for t in tensors], training_batches=tensors, blocks=blocks)
