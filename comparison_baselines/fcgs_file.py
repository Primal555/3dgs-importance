"""FCGS 原始场景文件编解码。只在独立的 gs_fcgs 环境中运行。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np
from plyfile import PlyData, PlyElement
import torch

from .attribute_codec_worker import FCGS_RATES, UPSTREAM
from .fcgs_cdf import TABLE_BYTES
from .packing import sha256_file
from .run import _json


CHUNKS = (2_000_000, 1_000_000, 1_000_000)
XYZ = ['x', 'y', 'z']
DC = [f'f_dc_{i}' for i in range(3)]
SH = [f'f_rest_{i + 15 * channel}' for i in range(15) for channel in range(3)]
GEO = ['opacity'] + [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)]
WIRE = XYZ + DC + SH + GEO
PLY = XYZ + ['nx', 'ny', 'nz'] + DC + [f'f_rest_{i}' for i in range(45)] + GEO


class FixedRows(torch.nn.Module):
    """收发两端的上下文 MLP 输入行数不同，统一 GEMM 形状避免熵解码累积舍入误差。"""
    rows = 16384

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        if not len(x):
            return self.layer(x)
        padded = torch.nn.functional.pad(x.contiguous(), (0, 0, 0, (-len(x)) % self.rows))
        return torch.cat([self.layer(block) for block in padded.split(self.rows)])[:len(x)]


def _prepare_model(repo, work):
    """只对本次工作进程的私有副本调整显存使用，保留上游模型和权重。"""
    patch = Path(__file__).with_name('fcgs_memory.patch').resolve()
    shutil.copytree(repo / 'model', work / 'model', ignore=shutil.ignore_patterns('__pycache__'))
    subprocess.run(['git', 'apply', '--no-index', str(patch)], cwd=work, check=True)
    return sha256_file(patch)


def load_codec(repo, rate):
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != UPSTREAM['fcgs'][1] or rate not in {str(x) for x in FCGS_RATES}:
        raise ValueError(f'FCGS 版本或档位不匹配，{revision}，{rate}')
    sys.path.insert(0, str(repo.resolve()))
    with tempfile.TemporaryDirectory() as work:
        patch_digest = _prepare_model(repo, Path(work))
        sys.path.insert(0, work)
        try:
            from model.FCGS_model import FCGS
        finally:
            sys.path.pop(0)

    weights = repo / 'checkpoints' / f'checkpoint_{rate}.pkl'
    codec = FCGS(Q=1, resolutions_list=[300, 400, 500],
                 resolutions_list_3D=[70, 80, 90], norm_radius=3).cuda().eval()
    codec.load_state_dict(torch.load(str(weights), map_location='cpu', weights_only=True), strict=True)
    for context in (codec.latdim_2_griddim_fea, codec.fea_channel_ctx, codec.feq_channel_ctx):
        for layer in list(context.modules()):
            for name, child in list(layer.named_children()):
                if isinstance(child, torch.nn.Linear):
                    setattr(layer, name, FixedRows(child))
    return codec, dict(upstream_revision=revision, weights_sha256=sha256_file(weights),
                       tmc3_sha256=sha256_file(shutil.which('tmc3')), torch=str(torch.__version__),
                       entropy_mlp_rows=FixedRows.rows, entropy_chunks=list(CHUNKS),
                       memory_patch_sha256=patch_digest, cdf_table_bytes=TABLE_BYTES)


def _read_block(data):
    return np.stack([data[name] for name in WIRE], axis=1).astype(np.float32, copy=False)


def _write_block(xyz, features):
    values = torch.cat((xyz, features), dim=1).cpu().numpy()
    if values.shape[1] != len(WIRE) or not np.isfinite(values).all():
        raise ValueError('FCGS 解码属性异常')
    vertex = np.zeros(len(values), dtype=[(name, '<f4') for name in PLY])
    for i, name in enumerate(WIRE):
        vertex[name] = values[:, i]
    return vertex


@torch.no_grad()
def encode(repo, ply, out, rate):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    codec, metadata = load_codec(repo, rate)
    vertex = PlyData.read(str(ply))['vertex'].data
    size = 1_100_000 if 1_000_000 < len(vertex) < 1_100_000 else 1_000_000
    checks = []
    with tempfile.TemporaryDirectory(dir=out) as directory:
        work = Path(directory)
        for i, start in enumerate(range(0, len(vertex), size)):
            packet = work / rate / str(i)
            packet.mkdir(parents=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            x = torch.from_numpy(_read_block(vertex[start:start + size])).cuda()
            encoded = codec.compress(x[:, :3].contiguous(), x[:, 3:].contiguous(),
                                     root_path=str(packet), chunk_size_list=CHUNKS, determ_codec=True)
            del x
            torch.cuda.synchronize()
            encoded_at = time.monotonic()
            xyz, attributes = codec.decomprss(root_path=str(packet), chunk_size_list=CHUNKS)
            torch.testing.assert_close(xyz, encoded[0], atol=0, rtol=0)
            torch.testing.assert_close(attributes, encoded[1], atol=2e-5, rtol=1e-5)
            checks.append(dict(points=len(xyz), encode_seconds=encoded_at - t,
                               roundtrip_seconds=time.monotonic() - t,
                               max_abs_error=(attributes - encoded[1]).abs().max().item(),
                               peak_mib=torch.cuda.max_memory_allocated() / 2**20))
            print(checks[-1], flush=True)
            del encoded, xyz, attributes
        # 目录名同时传达模型档位和分块编号，全部 ZIP 开销参与计费。
        with zipfile.ZipFile(work / 'bins.zip', 'w', compression=zipfile.ZIP_STORED) as archive:
            for file in sorted((work / rate).glob('*/*')):
                name = file.relative_to(work).as_posix()
                archive.writestr(zipfile.ZipInfo(name), file.read_bytes())
        os.replace(work / 'bins.zip', out / 'bins.zip')
    metadata.update(input_ply=str(ply), input_sha256=sha256_file(ply), input_point_count=len(vertex),
                    point_count=len(vertex), config=rate, chunk_points=size, chunks=checks,
                    archive_bytes=(out / 'bins.zip').stat().st_size,
                    elapsed_seconds=time.monotonic() - started)
    _json(out / 'encode.json', metadata)


def unpack(archive, destination):
    with zipfile.ZipFile(archive) as stream:
        members = stream.namelist()
        if not members or len(members) != len(set(members)):
            raise ValueError('FCGS 码流为空或包含重复文件')
        rates, blocks = set(), set()
        for name in members:
            parts = name.split('/')
            if (len(parts) != 3 or parts[0] not in {str(x) for x in FCGS_RATES}
                    or not parts[1].isdecimal() or str(int(parts[1])) != parts[1]
                    or parts[2] in ('', '.', '..') or '\\' in name or ':' in name):
                raise ValueError(f'FCGS 码流目录异常，{name}')
            rates.add(parts[0])
            blocks.add(int(parts[1]))
        if len(rates) != 1 or blocks != set(range(len(blocks))):
            raise ValueError('FCGS 分块编号或模型档位异常')
        rate = rates.pop()
        if any(f'{rate}/{i}/xyz_gpcc.bin' not in members for i in blocks):
            raise ValueError('缺少 G-PCC 坐标码流')
        stream.extractall(destination)
    return rate, len(blocks)


@torch.no_grad()
def decode(repo, archive, ply):
    ply.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ply.parent) as directory:
        rate, count = unpack(archive, directory)
        codec, metadata = load_codec(repo, rate)
        blocks = []
        for i in range(count):
            packet = Path(directory) / rate / str(i)
            blocks.append(_write_block(*codec.decomprss(root_path=str(packet), chunk_size_list=CHUNKS)))
        vertex = np.concatenate(blocks)
        staged = Path(directory) / 'received.ply'
        PlyData([PlyElement.describe(vertex, 'vertex')], byte_order='<').write(str(staged))
        os.replace(staged, ply)
        print(dict(metadata, points=len(vertex), peak_mib=torch.cuda.max_memory_allocated() / 2**20))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command, paths in [('encode', ('repo', 'ply', 'out')), ('decode', ('repo', 'archive', 'ply'))]:
        sub = commands.add_parser(command)
        for path in paths:
            sub.add_argument('--' + path, required=True, type=Path)
        if command == 'encode':
            sub.add_argument('--rate', choices=[str(x) for x in FCGS_RATES], required=True)
    args = vars(parser.parse_args())
    (encode if args.pop('command') == 'encode' else decode)(**args)
