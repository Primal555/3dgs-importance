"""主机缓存、留出集时机，以及验证被中断后的精确续训。"""
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import torch

from gaussian_jscc import channel_host_memory as hm
from gaussian_jscc import progressive_attribute_experiment as train
from gaussian_jscc import semantic_attribute_experiment as semantic
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_semantic_attribute_controls import build_fixture, cameras, options, synthetic_render
from utils.general_utils import PILtoTorch


def enable(monkeypatch, tmp_path):
    monkeypatch.setenv('GS_CHANNEL_HOST_DIR', str(tmp_path/'host'))
    monkeypatch.setenv('GS_CHANNEL_RESERVE_MIB', '0')
    if sys.platform == 'win32':
        # 并发文件锁由服务器上的 Linux 进程实测。
        monkeypatch.setattr(hm, 'exclusive', lambda path: nullcontext())


def test_photo_eviction_is_exact_and_bounded(tmp_path):
    pool = hm.PhotoPool(8*6*3*4)
    photos = []
    for i in range(2):
        p = tmp_path/f'{i}.jpg'
        Image.fromarray(np.random.default_rng(i).integers(256, size=(12, 16, 3), dtype=np.uint8)).save(p)
        with Image.open(p) as im:
            tensor = PILtoTorch(im, (8, 6)).clamp(0, 1)
        camera = SimpleNamespace(image_width=8, image_height=6, original_image=tensor, image_name=str(i))
        proxy = hm.PhotoCamera(camera, p, pool)
        assert camera.original_image is None and proxy.image_name == str(i)
        assert torch.equal(tensor, proxy.original_image)
        assert pool.used == pool.limit and len(pool.images) == 1
        photos.append((proxy, tensor))
    assert torch.equal(photos[0][0].original_image, photos[0][1])
    pool.clear()
    assert pool.used == 0 and not pool.images


def test_host_pressure_releases_only_recomputable_state(tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path)
    host = hm.ChannelHost(tmp_path)
    host.reserve = 50
    ref = SimpleNamespace(cache={1: torch.zeros(1)}, cached_bytes=4)
    scene = SimpleNamespace(reference=ref, _semantic_render_geometry=object(), raw=torch.ones(1))
    with patch.object(host, 'record', side_effect=[{'MemAvailable': 20}, {'MemAvailable': 25},
                                                   {'MemAvailable': 60}]), patch.object(hm.time, 'sleep') as sleep:
        host.headroom('probe', 1, [scene])
    sleep.assert_called_once()
    assert not ref.cache and not ref.cached_bytes and not hasattr(scene, '_semantic_render_geometry')
    assert scene.raw.item() == 1


def test_gpu_guard_counts_existing_pool_and_yields_after_checkpoint(tmp_path, monkeypatch):
    enable(monkeypatch, tmp_path)
    monkeypatch.setenv('GS_CHANNEL_GPU_RESERVE_MIB', '768')
    gpu = torch.device('cuda')
    props = SimpleNamespace(total_memory=24000*hm.MIB)
    with patch.object(torch.cuda, 'current_device', return_value=1), \
         patch.object(torch.cuda, 'get_device_properties', return_value=props):
        host = hm.ChannelHost(tmp_path, device=gpu, memory_fraction=.1)
        assert host.device == torch.device('cuda:1')
        with pytest.raises(ValueError, match='memory-fraction'):
            hm.ChannelHost(tmp_path, device=gpu)
    saved = []
    with patch.object(torch.cuda, 'memory_reserved', return_value=1200*hm.MIB), \
         patch.object(torch.cuda, 'mem_get_info', side_effect=[
             (1968*hm.MIB, props.total_memory), (1967*hm.MIB, props.total_memory),
             (2400*hm.MIB, props.total_memory)]):
        host.check_gpu(17, lambda: saved.append(17))
        with pytest.raises(SystemExit) as exc, host.validation('v', 18, [], lambda: saved.append(18)):
            pytest.fail('显存不足时不应开始验证')
        assert exc.value.code == 75
        assert saved == [18]
        with host.validation('v', 18, []):
            pass
    records = [json.loads(l) for l in (tmp_path/'host_memory.jsonl').read_text().splitlines()]
    assert [r['step'] for r in records if r['event'] == 'yield_gpu'] == [18]


def test_shared_batches_match_unmanaged_run_and_resume_pending_validation(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    loaded, checked = [], []
    def views(*a, **kw):
        kw.pop('photo_pool', None)
        return cameras(*a, **kw)

    def inspect(model, scene, cache, args, folder, **kw):
        checked.append((scene.name, folder.parent.name))
        return []

    def track(*a, **kw):
        loaded.append(a[0]['name'])
        return real_scene(*a, **kw)

    real_scene = train.make_scene
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render), \
         patch('gaussian_jscc.rendering.load_cameras', side_effect=views), \
         patch('comparison_baselines.run._execute'), patch.object(train, 'assess', side_effect=inspect), \
         patch.object(train, 'make_scene', side_effect=track):
        source, held = build_fixture(tmp_path)
        with patch.object(semantic, 'diagnostic_plots'), patch.object(semantic, 'write_plots'):
            semantic.main(options(source, held, tmp_path/'semantic', arm=PRIVATE_ONLY))
        slot = tmp_path/'semantic'/PRIVATE_ONLY/'checkpoints/final.pt'

        def args(name):
            return train.parser().parse_args(['--semantic-checkpoint', str(slot), '--out', str(tmp_path/name),
                '--bootstrap-steps', '2', '--render-steps', '2', '--neighbor-steps', '0',
                '--three-tier-scratch', '--local-response-weight', '.1', '--hidden', '16',
                '--views-per-step', '2', '--validate-every', '2', '--save-every', '1', '--trials', '1',
                '--no-lpips', '--device', 'cpu', '--cpu-threads', '1', '--digital-python', sys.executable])

        train.main(args('plain'))
        enable(monkeypatch, tmp_path)
        loaded.clear()
        resume = args('bounded')
        with patch.object(train, 'assess', side_effect=InterruptedError), pytest.raises(InterruptedError):
            train.main(resume)
        assert loaded == ['truck', 'playroom']
        assert len(list((tmp_path/'host').glob('*.pt'))) == 2
        checked.clear()
        resume.resume = True
        with patch.object(train, 'cache_scene', wraps=train.cache_scene) as compute:
            train.main(resume)
            assert [c.args[1].name for c in compute.call_args_list] == ['drjohnson']
        assert loaded[-1] == 'drjohnson'
        assert checked[:2] == [('truck', 'layer_01_bootstrap_00002'), ('playroom', 'layer_01_bootstrap_00002')]
        assert ('drjohnson', 'final') in checked
    a, b = [torch.load(tmp_path/name/'checkpoints/latest.pt', weights_only=True) for name in ('plain', 'bounded')]
    assert a['progress'] == b['progress']
    for k, tensor in a['state'].items():
        assert torch.equal(tensor, b['state'][k]), k
    logs = [json.loads(line)['event'] for line in (tmp_path/'bounded/host_memory.jsonl').read_text().splitlines()]
    assert 'begin:final' in logs and 'end:final' in logs
