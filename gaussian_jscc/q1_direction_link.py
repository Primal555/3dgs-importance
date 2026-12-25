"""q1 方向学习的坐标收包、增益重放和可微信道。"""
from dataclasses import dataclass

import torch

from .attribute_context_layout import masked_batch, scene_layout
from .attribute_neighborhood import Neighborhood, neighborhood
from .center_link import noise
from .data import Geometry
from .geometry_reliability import variance_from_copies
from .online_geometry_scene import BLOCK, Source
from .position_delivery import delivered_positions
from .q1_symbol_layout import prefix_observation


SNR = 10.


def source_scene(scene):
    if scene.geometry.bits != 16:
        raise ValueError('坐标 JSCC 需要 XYZ16 Morton 块')
    return Source(scene.name, scene.raw, scene.geometry.quantize(scene.raw[:, :3]).numpy(),
                  scene.geometry, scene.degree, scene.record, scene.spec['source'], scene.order.numpy())


@dataclass
class Delivery:
    layout: torch.Tensor       # 原块顺序，仅发送端使用
    unit: torch.Tensor         # 按每个块实际收到的点紧凑排列
    frame: Geometry
    gain_noise: torch.Tensor   # 三份独立噪声，重放只取当前块
    power: float
    seed: int
    fields: dict
    tx_graph: Neighborhood = None
    rx_graph: Neighborhood = None

    def select(self, rows):
        def pick(g):
            if g is not None:
                return Neighborhood(g.ids[rows].long(), g.valid[rows], g.position[rows])
        return Delivery(self.layout[rows], self.unit[rows], self.frame,
                        self.gain_noise[:, rows], self.power, self.seed, self.fields,
                        pick(self.tx_graph), pick(self.rx_graph))


@torch.no_grad()
def cache_graph(search, xyz, active, chunk=128):
    """只缓存固定的 256 点块。坐标和边特征保持原精度，局部索引压成 uint8。"""
    if active.shape[1] > 256:
        raise ValueError('邻域缓存只支持块内索引 0 到 255')
    parts = [neighborhood(search, x, mask)
             for x, mask in zip(xyz.split(chunk), active.split(chunk), strict=True)]
    return Neighborhood(torch.cat([p.ids.byte() for p in parts]),
                        torch.cat([p.valid for p in parts]), torch.cat([p.position for p in parts]))


@torch.no_grad()
def coordinate_draw(model, source, q, seed):
    """全场接收一次坐标。三次增益观测减去各自均值后，公共的发送信号严格抵消。"""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('缓存坐标时必须冻结坐标 JSCC')
    counts = q.sum(1).cpu().numpy()
    if (q.dtype != torch.long or q.shape != (source.blocks, BLOCK) or q.min() < 0 or q.max() != 1
            or counts.min() < 1 or q.flatten()[len(source.raw):].any()):
        raise ValueError('q1 训练布局要求每个 Morton 块至少保留一个有效点')
    points = source.grid[q.flatten()[:len(source.raw)].bool().cpu().numpy()] / 65535.
    # q1 每个非空块只有一个增益，原协议将它展开为 [blocks, 4] 后发三次。
    # 只缓存与当前编码器无关的部分。实际的 IQ 波形在每次前向中重新生成。
    slots = model.gain_prior.mean.new_empty(len(q), 4)
    copies = torch.stack([noise(slots, seed+i, SNR) for i in (37, 33, 34)])
    power = variance_from_copies(copies)
    common = model.frame_packet(source.geom, None, copies, power, SNR, seed)
    rx = model.decode_coordinates(points, counts, source.geom, SNR, seed, common)
    live = torch.arange(BLOCK, device=slots.device)[None] < torch.as_tensor(counts, device=slots.device)[:, None]
    unit = rx.unit.new_zeros(*q.shape, 3)
    unit[live] = rx.unit
    frame = Geometry(rx.frame[:3], rx.frame[3:], 16)
    return Delivery(q.to(slots.device), unit, frame, copies, power, seed, dict(rx.fields))


def gain_channel(model, gains, copies, power):
    """使用本步块增益和冻结的 JSCC，允许梯度穿过增益编解码器回到信道编码器。"""
    if gains.shape != (copies.shape[1], 1) or copies.shape != (3, len(gains), 4):
        raise ValueError('当前 q1 增益与缓存的信道布局不符')
    normalizer = model.gain_normalizer
    encoded = gains if normalizer is None else normalizer.encode(gains)
    table = model.gain_curve.dictionary()
    iq = model.gain_curve.encode(encoded[:, 0].log2().sigmoid(), table)
    observations = (iq.unsqueeze(0) + copies).mean(0)
    return model.decode_gains(observations[:, None], table, power)


class GeometryBank:
    """每个场景只保留有限份全 q1 收包和一份当前缺点布局，按访问编号可直接续训。"""
    def __init__(self, model, scene, seed, index, draws):
        self.model, self.scene = model, scene
        self.source = source_scene(scene)
        self.seed = seed + index * 100003
        self.base = 200000000 + 64*((seed*104729) % 500000 + index*100000)
        self.draws = draws
        self.uniform = {}
        self.mixed = None
        self.mask = torch.arange(self.source.blocks*BLOCK).view(-1, BLOCK) < len(scene.raw)

    def clear_graphs(self):
        for batch in self.uniform.values():
            batch.tx_graph = batch.rx_graph = None

    @torch.no_grad()
    def cache_graphs(self, attr, cache, number):
        batch = self.get('bootstrap', False, number)
        if batch.rx_graph is not None:
            return
        # 发送端只读源坐标。接收端为每份独立坐标收包建图。删点布局不复用这两张图。
        active = batch.layout.bool()
        batch.tx_graph = next((b.tx_graph for b in self.uniform.values() if b.tx_graph is not None), None)
        if batch.tx_graph is None:
            attr.set_scene_geometry(self.scene.geometry)
            unit = delivered_positions(cache[..., :3], batch.layout, attr.cfg)
            batch.tx_graph = cache_graph(attr.neighbor, unit, active)
        attr.set_scene_geometry(batch.frame)
        batch.rx_graph = cache_graph(attr.neighbor, batch.unit, active)

    def get(self, phase, mixed, number):
        if not mixed:
            # 每轮平移一次，避免每六次固定一次的有限无噪声更新只见到奇数槽位。
            epoch, index = divmod(number, self.draws)
            slot = (epoch + index) % self.draws
            if slot not in self.uniform:
                self.uniform[slot] = coordinate_draw(self.model, self.source, self.mask.long(), self.base+slot*64)
            return self.uniform[slot]
        # 预训练一轮块采样使用一张全场删点图。整场渲染每次更新都重新抽样。
        slot = (number*self.scene.record['blocks_per_batch']//self.source.blocks
                if phase == 'bootstrap' else 50000+number)
        seed = self.base + (1000+slot)*64
        if self.mixed is None or self.mixed.seed != seed:
            parts = scene_layout(self.scene, 1, self.seed+slot*1009)
            layout = torch.cat([torch.nn.functional.pad(q, (0, BLOCK-q.size(1))) for q in parts])
            self.mixed = coordinate_draw(self.model, self.source, layout, seed)
        return self.mixed


def pack_rows(x, source, target):
    out = x.new_zeros(*target.shape, x.shape[-1])
    out[target] = x[source]
    return out


def channel_forward(model, geometry, scene, data, batch, *, finite, mixed, generator=None, prefix_visit=None):
    """发送、压紧 q0、加噪、按收包建立邻域。只把监督用的张量恢复到原槽位。"""
    model.set_scene_geometry(scene.geometry)
    q = batch.layout
    active = q.bool()
    if mixed:
        data = masked_batch(model, data, q, local_response=True)
    f = data[..., :59]
    y = data[..., 59:59+model.cfg.latent_dim]
    exact = delivered_positions(f[..., :3], q, model.cfg)
    tx = {}
    sent, gains = model.encode(y, q, SNR, xyz=exact, graph=batch.tx_graph,
                               encoding_details=tx, source_attributes=f[..., 3:])
    scales = gain_channel(geometry, gains, batch.gain_noise, batch.power)
    signal = model.transmit(sent, SNR, noiseless=finite, generator=generator)
    live = (torch.arange(q.shape[1], device=q.device)[None] < q.sum(1, keepdim=True)
            if mixed else active)
    # q1 的正档只有一种长度，协议按块内保留点的原顺序收取。
    observed = pack_rows(signal, active, live) if mixed else signal
    target = None
    if model.training and not finite:
        target = pack_rows(sent.detach(), active, live) if mixed else sent.detach()
    model.set_scene_geometry(batch.frame)
    wire = {}
    paired = prefix_visit is not None
    rx_xyz, rx_live = batch.unit, live
    graph = batch.rx_graph
    if graph is None and model.layer_config.q1_layout != 'plain':
        graph = neighborhood(model.neighbor, rx_xyz, rx_live)
    if paired:
        if not model.training or model.layer_config.q1_layout != 'ordered':
            raise ValueError('缩短前缀仅用于有序 q1 预训练')
        # 成对合批。接收端从第一层开始就看不到尾部，两个副本隔块计算邻居。
        observed = torch.cat((observed, prefix_observation(observed, prefix_visit)))
        rx_xyz = torch.cat((rx_xyz, rx_xyz))
        rx_live = torch.cat((live, live))
        graph = Neighborhood(*(torch.cat((x, x)) for x in (graph.ids, graph.valid, graph.position)))
        scales = torch.cat((scales, scales))
        wire['paired_prefix'] = True
        if target is not None:
            masks = model.wire_repair.training_masks(model, live.long(), 1, 16)
            wire['replay_masks'] = tuple(torch.cat((m, m)) for m in masks)
    recovered, _ = model.receive(observed, scales, rx_live.long(), rx_xyz, SNR,
                                 noise_variance=0. if finite else batch.power*.5,
                                 wire_target=target, wire_details=wire, graph=graph)
    # 让属性、局部响应和 latent 监督经过同一份恢复张量，便于直接测量各项梯度。
    # 混档时解码器只读取紧凑收包，源槽位只用来对齐监督。
    source_live = torch.cat((active, active)) if paired else active
    aligned = pack_rows(recovered, rx_live, source_live) if mixed else recovered
    decoded_y = aligned
    if paired:
        aligned, partial_y = aligned.chunk(2)
        decoded_y = torch.cat((aligned, partial_y))
    decoder_input = pack_rows(decoded_y, source_live, rx_live) if mixed else decoded_y
    pred = model.semantic.decode(decoder_input, rx_live, rx_xyz)
    # 原始属性监督和局部响应使用源坐标系。渲染使用实际接收的世界坐标。
    world = batch.frame.denormalize(batch.unit[live])
    original_unit = (world-scene.geometry.lower.to(world))/scene.geometry.span.to(world)
    ordered = pack_rows(pred, rx_live, source_live) if mixed else pred
    ordered[..., :3][source_live] = torch.cat((original_unit, original_unit)) if paired else original_unit
    wire['transmitted_power'] = sent.square().sum()/(8*active.sum())
    if paired:
        ordered, partial = ordered.chunk(2)
        wire['prefix_reconstruction'] = (partial, partial_y, dict(transmitted_power=wire['transmitted_power']))
        wire['full_signal'] = sent
    if tx:
        with torch.no_grad():
            z, u, g = tx['unprotected'][active], tx['direction_basis'][active], tx['direction_gain'][active]
            after = sent[active]
            def projected(v):
                return (u*v[..., None]).sum(-2).square().sum()
            before = z.square().sum(-1)
            wire['direction_stats'] = dict(
                transferred=(projected(after)-projected(z))/before.sum().clamp_min(1.e-20),
                power_error=((after.square().sum(-1)-before).abs()/before.clamp_min(1.e-20)).max(),
                **{f'boost_{i+1}': v for i, v in enumerate(g.mean(0))})
    return data, (ordered, aligned, wire), world
