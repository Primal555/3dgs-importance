"""Independently trainable channel layers around a frozen semantic codec."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from types import SimpleNamespace

import torch
from torch import nn

from .attribute_neighborhood import (MESSAGE_WIDTHS, AttributeContextLayer, neighborhood, received_context,
                                     spatial_increment)
from .channel_spatial import ChannelSpatialDenoiser
from .codec import channel
from .directional_protection import DirectionalProtection
from .matched_symbol_power import SymbolPower
from .modular_config import ModularCodecConfig
from .position_delivery import delivered_positions
from .progressive_pair_channel import BandMapping, PairMatcher
from .progressive_wire_repair import ProgressiveWireRepair
from . import q1_symbol_layout
from .semantic_attribute_codec import SemanticAttributeCodec
from .spatial_content import SpatialContentMapping
from .successive_channel import ChannelMapping, normalize_segment
from .tier_messages import MODE, TierMessageLayer


EIGHT_RATES = tuple(range(0, 65, 8))
THREE_RATES = (0, 8, 24, 48)
EXTENDED_RATES = (*THREE_RATES, 56)
SINGLE48_RATES = (0, 48)
EIGHT_FAMILY = 'progressive_attribute_eight_v1'
THREE_FAMILY = 'progressive_attribute_three_v1'
EXTENDED_FAMILY = 'progressive_attribute_three_plus8_v1'
Q2_PROXY_SEED = 0x512A0000


@dataclass(frozen=True)
class LayerConfig:
    rates: tuple = EIGHT_RATES
    hidden: int = 256
    power_floor: float = .01
    neighbor_hidden: int = 64
    neighbors: int = 16
    neighbor_mixed_only: bool = False
    q2_proxy_samples: int = 0
    uniform_q1_receiver: str = 'none'
    pair_mode: str = 'none'
    q3_decoder_extra_hidden: int = 0
    symbol_power: str = 'none'
    wire_repair: bool = False
    attribute_context: bool = False
    q2_sender_final_tiers: bool = False
    cooperative_through: int = 0
    repaired_prefix: bool = False
    separate_repairs: bool = False
    spatial_prefix: bool = False
    spatial_content: bool = False
    message_mode: str = 'scalar12'
    spatial_variant: str = 'base'
    low_modulation: bool = False
    directional_protection: bool = False
    joint_direction: bool = False
    block_directional_power: bool = False
    sensitive_subspace: bool = False
    learned_q1_direction: bool = False
    q1_render_sensitivity: bool = False
    q1_layout: str = 'plain'
    conditional_decoder: bool = False
    separate_geometry_tiers: bool = False
    split_q1_prediction: bool = False

    def __post_init__(self):
        object.__setattr__(self, 'rates', tuple(self.rates))
        if type(self.split_q1_prediction) is not bool or (self.split_q1_prediction and (
                self.rates != THREE_RATES or self.spatial_variant != 'split' or not self.attribute_context)):
            raise ValueError('独立 q1 前缀预测需要双分支三档属性邻域模型')
        if type(self.separate_geometry_tiers) is not bool or (self.separate_geometry_tiers
                                                              and not self.conditional_decoder):
            raise ValueError('分档几何适配需要启用条件语义解码器')
        if type(self.conditional_decoder) is not bool or (self.conditional_decoder and (
                self.rates != THREE_RATES or self.spatial_variant != 'split' or not self.attribute_context)):
            raise ValueError('条件语义解码使用含属性邻域的三档双分支信道')
        if self.joint_direction and (self.rates != THREE_RATES or self.spatial_variant != 'split'
                or not self.attribute_context or not self.wire_repair or self.directional_protection
                or self.learned_q1_direction or self.symbol_power != 'none' or self.q1_layout != 'plain'
                or self.q2_proxy_samples or self.cooperative_through):
            raise ValueError('三档联合方向保护需要独立的双分支信道、码字修复及属性邻域')
        if self.q1_layout != 'plain' and (self.q1_layout not in q1_symbol_layout.ARMS
                or self.spatial_variant != 'split' or self.learned_q1_direction
                or self.directional_protection or self.rates != THREE_RATES):
            raise ValueError('q1 符号组织实验使用独立的双分支信道')
        if type(self.q1_render_sensitivity) is not bool or (self.q1_render_sensitivity and
                (not self.learned_q1_direction or self.rates != THREE_RATES)):
            raise ValueError('渲染敏感度预测需要三档双分支 q1 发送端')
        if type(self.learned_q1_direction) is not bool or (self.learned_q1_direction and (
                self.spatial_variant != 'split' or self.directional_protection)):
            raise ValueError('端到端 q1 方向学习需要双分支，接收端直接解码')
        if type(self.sensitive_subspace) is not bool or (self.sensitive_subspace and (
                not self.directional_protection or self.block_directional_power or self.rates != THREE_RATES)):
            raise ValueError('逐点敏感方向使用三档双分支的等能量 q1')
        if type(self.block_directional_power) is not bool or (self.block_directional_power
                                                            and not self.directional_protection):
            raise ValueError('块内跨点功率调配需要启用可逆方向保护')
        if type(self.directional_protection) is not bool or (self.directional_protection and (
                self.spatial_variant != 'split' or self.symbol_power != 'none' or self.q2_proxy_samples)):
            raise ValueError('方向保护使用双分支收发器和无噪声前缀预测')
        if type(self.low_modulation) is not bool or (self.low_modulation and (
                not self.spatial_content or self.message_mode != 'scalar12' or self.spatial_variant != 'base')):
            raise ValueError('跨档调制需要原版内部空间交互和分属性消息')
        if self.spatial_variant not in ('base', 'noise', 'split', 'own_skip', 'surface') or (
                self.spatial_variant != 'base' and (not self.spatial_content or self.message_mode != 'scalar12')):
            raise ValueError('内部空间交互变体需启用 spatial_content 并保留原版属性消息')
        if self.message_mode not in MESSAGE_WIDTHS or (self.message_mode != 'scalar12' and (
                not self.attribute_context or not self.wire_repair or self.repaired_prefix or
                self.separate_repairs or self.q2_sender_final_tiers or self.cooperative_through or
                self.spatial_prefix or self.spatial_content != (self.message_mode == MODE)
                or self.q3_decoder_extra_hidden)):
            raise ValueError('属性消息对照使用基线的三档邻域、逐段码字修复和档间传递')
        if type(self.spatial_content) is not bool or (self.spatial_content and (
                not self.attribute_context or not self.wire_repair or self.repaired_prefix or
                self.separate_repairs or self.q2_sender_final_tiers or self.cooperative_through or
                self.spatial_prefix or self.q3_decoder_extra_hidden)):
            raise ValueError('信道内部空间交互实验使用原版三档邻域模型和逐段码字修复')
        if type(self.spatial_prefix) is not bool or (self.spatial_prefix and (
                not self.attribute_context or not self.wire_repair or self.repaired_prefix or
                self.separate_repairs or self.q2_sender_final_tiers or self.cooperative_through)):
            raise ValueError('空间前缀实验需要基线的逐段码字修复和分组属性邻域')
        if (self.rates not in (EIGHT_RATES, THREE_RATES, EXTENDED_RATES, SINGLE48_RATES) or
                any(type(x) is not int or x < 1 for x in (self.hidden, self.neighbor_hidden, self.neighbors)) or
                not math.isfinite(self.power_floor) or self.power_floor <= 0 or
                type(self.neighbor_mixed_only) is not bool or
                type(self.q2_proxy_samples) is not int or self.q2_proxy_samples < 0 or
                self.uniform_q1_receiver not in ('none', 'pointwise', 'spatial') or
                self.pair_mode not in ('none', 'random', 'nearest') or
                type(self.q3_decoder_extra_hidden) is not int or self.q3_decoder_extra_hidden < 0 or
                (self.q3_decoder_extra_hidden and (self.rates != THREE_RATES or self.pair_mode != 'none')) or
                (self.pair_mode != 'none' and self.rates != THREE_RATES) or
                type(self.wire_repair) is not bool or
                type(self.repaired_prefix) is not bool or (self.repaired_prefix and not self.wire_repair) or
                type(self.separate_repairs) is not bool or
                (self.separate_repairs and (not self.attribute_context or not self.wire_repair
                 or self.repaired_prefix or self.q2_sender_final_tiers or self.cooperative_through)) or
                type(self.attribute_context) is not bool or
                type(self.q2_sender_final_tiers) is not bool or (self.q2_sender_final_tiers and not self.attribute_context) or
                type(self.cooperative_through) is not int or self.cooperative_through not in (0, 2, 3) or
                (self.cooperative_through and (not self.attribute_context or not self.wire_repair or
                                              self.q2_sender_final_tiers)) or
                (self.attribute_context and (self.rates != THREE_RATES or self.pair_mode != 'none'
                 or self.symbol_power != 'none' or self.q2_proxy_samples or self.uniform_q1_receiver != 'none')) or
                (self.wire_repair and (self.rates != THREE_RATES or self.symbol_power != 'none' or
                                       self.pair_mode != 'none' or self.q2_proxy_samples)) or
                self.symbol_power not in ('none', 'amplitude', 'matched') or
                (self.symbol_power != 'none' and (self.rates != THREE_RATES or self.pair_mode != 'none'
                                                 or self.q2_proxy_samples))):
            raise ValueError('supported progressive rate table and positive channel dimensions required')

    def to_dict(self):
        config = asdict(self)
        if not self.conditional_decoder:
            del config['conditional_decoder']
        if not self.separate_geometry_tiers:
            del config['separate_geometry_tiers']
        # Preserve the identity of packets and checkpoints created before this option.
        if not self.neighbor_mixed_only:
            del config['neighbor_mixed_only']
        if not self.q2_proxy_samples:
            del config['q2_proxy_samples']
        if self.uniform_q1_receiver == 'none':
            del config['uniform_q1_receiver']
        if self.pair_mode == 'none':
            del config['pair_mode']
        if not self.q3_decoder_extra_hidden:
            del config['q3_decoder_extra_hidden']
        if self.symbol_power == 'none':
            del config['symbol_power']
        if not self.wire_repair:
            del config['wire_repair']
        if not self.repaired_prefix:
            del config['repaired_prefix']
        if not self.separate_repairs:
            del config['separate_repairs']
        if not self.spatial_prefix:
            del config['spatial_prefix']
        if not self.spatial_content:
            del config['spatial_content']
        if self.message_mode == 'scalar12':
            del config['message_mode']
        if self.spatial_variant == 'base':
            del config['spatial_variant']
        if not self.low_modulation:
            del config['low_modulation']
        if not self.directional_protection:
            del config['directional_protection']
        if not self.joint_direction:
            del config['joint_direction']
        if not self.block_directional_power:
            del config['block_directional_power']
        if not self.sensitive_subspace:
            del config['sensitive_subspace']
        if not self.learned_q1_direction:
            del config['learned_q1_direction']
        if not self.q1_render_sensitivity:
            del config['q1_render_sensitivity']
        if self.q1_layout == 'plain':
            del config['q1_layout']
        if not self.attribute_context:
            del config['attribute_context']
        if not self.split_q1_prediction:
            del config['split_q1_prediction']
        if not self.q2_sender_final_tiers:
            del config['q2_sender_final_tiers']
        if not self.cooperative_through:
            del config['cooperative_through']
        return config

    def receiver_config(self):
        config = self.to_dict()
        config.pop('split_q1_prediction', None)
        config.pop('q2_proxy_samples', None)
        config.pop('learned_q1_direction', None)
        config.pop('q1_render_sensitivity', None)
        config.pop('q1_layout', None)
        return config

    @property
    def layer_count(self):
        return len(self.rates)-1

    @property
    def family(self):
        if self.rates == SINGLE48_RATES:
            return 'single_rate_attributes48_v1'
        if self.rates == EXTENDED_RATES:
            return EXTENDED_FAMILY
        return EIGHT_FAMILY if self.rates == EIGHT_RATES else THREE_FAMILY


def validate_tiers(q, layers=8):
    if q.ndim != 2 or q.dtype != torch.long or ((q < 0) | (q > layers)).any():
        raise ValueError(f'expected padded int64 tiers in q0..q{layers}')


def sender_batches(batches, layouts, q2_proxies=None):
    """Keep local Monte Carlo draws indexed by original Morton block across batching."""
    if len(batches) != len(layouts) or (q2_proxies is not None and len(q2_proxies) != len(layouts)):
        raise ValueError('sender batch, layout and cached proxy counts must match')
    first_block = 0
    for i, (batch, q) in enumerate(zip(batches, layouts)):
        yield batch, q, first_block, None if q2_proxies is None else q2_proxies[i]
        first_block += len(q)


def spatial_batches(batches, layouts, groups):
    """合并同宽、同最高档的连续批次，块边界及末批长度保留。"""
    if len(batches) != len(layouts) or groups < 1:
        raise ValueError('整场批次数与档位布局不匹配')
    start = 0
    while start < len(batches):
        end = start+1
        while (end < min(start+groups, len(batches))
               and batches[end].shape[1:] == batches[start].shape[1:]
               and layouts[end].max() == layouts[start].max()):
            end += 1
        part = batches[start:end]
        data = torch.cat(part) if len(part) > 1 else part[0]
        tiers = torch.cat(layouts[start:end]) if len(part) > 1 else layouts[start]
        yield data, tiers, tuple(map(len, part))
        start = end


def evaluation_batches(model, cached, layouts, proxies=None, *, separate=False):
    groups = getattr(model, 'spatial_eval_groups', 1)
    if groups == 1 or proxies is not None or separate:
        for data, q, first, proxy in sender_batches(cached, layouts, proxies):
            yield data, q, first, proxy, None
        return
    first = 0
    for data, q, chunks in spatial_batches(cached, layouts, groups):
        yield data, q, first, None, chunks
        first += len(q)


def state_digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode())
        result.update(str((value.dtype, tuple(value.shape))).encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def load_semantic_slot(path):
    """Accept either semantic family once its fixed final checkpoint is ready."""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('family') != 'semantic_attribute_controls_v1':
        raise ValueError('expected semantic_attribute_controls_v1 checkpoint')
    settings = saved['plan']['settings']
    if saved['progress']['step'] != settings['bootstrap_steps'] + settings['render_steps']:
        raise ValueError('semantic slot requires the completed fixed-final weights')
    semantic = SemanticAttributeCodec(saved['arm'], ModularCodecConfig.from_dict(saved['config']))
    semantic.load_state_dict(saved['model'], strict=True)
    semantic.eval().requires_grad_(False)
    return semantic, saved


class LayeredAttributeCodec(nn.Module):
    def __init__(self, semantic, layer_config=None):
        super().__init__()
        self.semantic = semantic.eval().requires_grad_(False)
        self.cfg = semantic.cfg  # Geometry/attribute conventions remain those of the semantic source.
        self.layer_config = layer_config or LayerConfig()
        c, d = self.layer_config, self.cfg.latent_dim
        if c.q1_layout == 'ordered':
            self.register_buffer('q1_power_progress', torch.ones(()))
        self.prefix_widths = tuple(2*rate for rate in c.rates)
        self.segment_widths = tuple(b-a for a, b in zip(self.prefix_widths, self.prefix_widths[1:]))
        if c.pair_mode != 'none' and (self.cfg.position_delivery != 'quantized' or self.cfg.position_bits != 16):
            raise ValueError('q3 pair topology requires shared XYZ16')
        self.matcher = PairMatcher(c.pair_mode) if c.pair_mode != 'none' else None
        def mapping(j, inputs, outputs, *, receiver=False, **kwargs):
            if c.spatial_content:
                return SpatialContentMapping(inputs, outputs, c.hidden, previous_dim=d if j else 0,
                    own_skip=receiver and j == 0 and c.spatial_variant == 'own_skip',
                    split=c.spatial_variant == 'split',
                    surface=c.spatial_variant == 'surface',
                    noise_dim=j+2 if receiver and c.spatial_variant == 'noise' else 0, **kwargs)
            cls = BandMapping if self.matcher and j == 2 else ChannelMapping
            return cls(inputs, outputs, c.hidden, **kwargs)
        self.encoders = nn.ModuleList(mapping(j, d if j == 0 else 2*d, width)
                                      for j, width in enumerate(self.segment_widths))
        self.decoders = nn.ModuleList(mapping(j-1, 2*rate+j+(d if j > 1 else 0),
            d, residual=j > 1, receiver=True,
            **({'extra_hidden': c.q3_decoder_extra_hidden} if j == 3 and c.q3_decoder_extra_hidden else {}))
            for j, rate in enumerate(c.rates[1:], 1))
        if c.separate_repairs:
            for layer, decoder in enumerate(self.decoders[1:], 2):
                decoder.repair_projection = nn.Parameter(self.initial_repair_weights(layer, decoder.input.weight))
        spatial = SimpleNamespace(latent_dim=d, rates=c.rates, channel_denoiser_mode='spatial',
            channel_denoiser_neighbors=c.neighbors, channel_denoiser_hidden=c.neighbor_hidden)
        self.neighbor = ChannelSpatialDenoiser(spatial, c.layer_count)
        self.q1_receiver = None
        if c.uniform_q1_receiver != 'none':
            spatial.channel_denoiser_mode = c.uniform_q1_receiver
            self.q1_receiver = ChannelSpatialDenoiser(spatial, 1)
        self.register_buffer('neighbor_enabled', torch.tensor(False))
        self.symbol_power = (nn.ModuleList(SymbolPower(w, matched=c.symbol_power == 'matched')
                                          for w in self.segment_widths)
                             if c.symbol_power != 'none' else None)
        self.wire_repair = None
        if c.wire_repair:
            with torch.random.fork_rng(devices=[]):
                self.wire_repair = ProgressiveWireRepair(self.prefix_widths, repaired_prefix=c.repaired_prefix)
        self.attribute_context = None
        if c.attribute_context:
            from .semantic_attribute_codec import PRIVATE_ONLY
            if semantic.arm != PRIVATE_ONLY or self.cfg.position_bits != 16 or self.cfg.position_delivery != 'quantized':
                raise ValueError('attribute context requires the private 40/16/72 semantic model and XYZ16')
            with torch.random.fork_rng(devices=[]):
                self.attribute_context = nn.ModuleList(
                    TierMessageLayer(j) if c.message_mode == MODE else
                    AttributeContextLayer(hidden=MESSAGE_WIDTHS[c.message_mode], vector=c.message_mode == 'vector12',
                                          planned_sender=c.q2_sender_final_tiers and j == 2)
                    for j in range(1, c.layer_count+1))
                if c.split_q1_prediction:
                    # 仅负责发送端模拟。与接收端等值初始化，保留通往 q1 主干的梯度。
                    self.attribute_context[0].predictor = deepcopy(self.attribute_context[0].receiver)
                if c.low_modulation:
                    from .attribute_neighborhood import LowTierModulation
                    for layer in self.attribute_context[1:]:
                        for group in layer.receiver.groups:
                            group.low_modulation = LowTierModulation(group.query.in_features, group.query.out_features)
                if c.cooperative_through:
                    from .attribute_sharing_refinement import CooperativeIncrement
                    for j in range(2, c.cooperative_through+1):
                        self.attribute_context[j-1].cooperation = CooperativeIncrement(
                            j, self.prefix_widths[j-1], self.prefix_widths[j])
        self.protection = None
        if c.joint_direction:
            from .joint_direction import layers
            with torch.random.fork_rng(devices=[]):
                self.protection = layers()
        if c.directional_protection:
            with torch.random.fork_rng(devices=[]):
                if c.sensitive_subspace:
                    from .sensitive_subspace import SensitiveSubspace
                    self.protection = nn.ModuleList([SensitiveSubspace()])
                else:
                    self.protection = nn.ModuleList(DirectionalProtection(w, block_power=c.block_directional_power)
                                                    for w in self.segment_widths)
        self.direction_sender = None
        if c.learned_q1_direction:
            from .direction_distillation import ChannelDirectionSender
            with torch.random.fork_rng(devices=[]):
                if c.q1_render_sensitivity:
                    from .q1_render_sensitivity import SensitivitySender
                    self.direction_sender = SensitivitySender(c.hidden)
                else:
                    self.direction_sender = ChannelDirectionSender(c.hidden)
        self.delivery_decoder = None
        if c.conditional_decoder:
            from .conditional_attribute_decoder import ConditionalDecoder
            with torch.random.fork_rng(devices=[]):
                self.delivery_decoder = ConditionalDecoder(self.semantic, separate_geometry_tiers=c.separate_geometry_tiers)
        self.active_stage = None
        self.train_semantic = False

    @property
    def attr_mean(self):
        return self.semantic.attr_mean

    @property
    def attr_std(self):
        return self.semantic.attr_std

    def train(self, mode=True):
        super().train(mode)
        self.semantic.train(mode and self.train_semantic)
        if mode and self.train_semantic:
            for tier, (encoder, decoder) in enumerate(zip(self.encoders, self.decoders), 1):
                encoder.train(tier == self.active_stage)
                decoder.train(tier == self.active_stage)
            self.neighbor.eval()
        return self

    def set_scene_geometry(self, geometry):
        if self.matcher is not None:
            self.matcher.set_geometry(geometry)
        self.semantic.set_scene_geometry(geometry)
        self.neighbor.set_scene_geometry(geometry)
        if self.q1_receiver is not None:
            self.q1_receiver.set_scene_geometry(geometry)

    def load_shared_q1_state(self, state):
        """只在拆分时调用。常规续训直接恢复两套已独立优化的参数。"""
        target = 'attribute_context.0.predictor.'
        if not self.layer_config.split_q1_prediction or any(k.startswith(target) for k in state):
            raise ValueError('需要共享 q1 邻域恢复参数的原始存档')
        source = 'attribute_context.0.receiver.'
        extra = {target + k[len(source):]: v for k, v in state.items() if k.startswith(source)}
        self.load_state_dict({**state, **extra}, strict=True)

    def identity(self):
        spec = dict(semantic=self.cfg.to_dict(), arm=self.semantic.arm, channel=self.layer_config.to_dict())
        return hashlib.sha256((json.dumps(spec, sort_keys=True)+state_digest(self.state_dict())).encode()).hexdigest()

    def initial_repair_weights(self, layer, weight):
        # 各自复制原增强段权重。初始时 Wz + Wδ自身 + Wδ邻域 等价于原解码器的输入投影。
        suffix = weight.detach()[:, self.prefix_widths[1]:self.prefix_widths[layer]]
        return suffix.repeat(1, 2)

    def advance(self, layer, received, scales, previous, active, snr, *, pair=None, decoder=None,
                increments=None, graph=None, noise_std=0.):
        prefix = received[..., :self.prefix_widths[layer]]
        gains = torch.cat([scales[:, j:j+1].expand(-1, width)
                           for j, width in enumerate(self.segment_widths[:layer])], dim=1)
        raw = prefix*gains[:, None]
        if pair is not None:
            # The newly received suffix is already in subband coordinates.
            cut = self.prefix_widths[layer-1]
            raw = torch.cat((pair.transform(raw[..., :cut]), raw[..., cut:]), dim=-1)
        inputs = [raw, scales[:, None, :layer].log2().expand(-1, active.shape[1], -1)]
        if layer > 1:
            inputs.append(previous if pair is None else pair.transform(previous))
        value = torch.cat(inputs, -1)
        decoder = self.decoders[layer-1] if decoder is None else decoder
        if self.layer_config.spatial_content:
            noise = None
            if self.layer_config.spatial_variant == 'noise':
                # 发送端模拟无噪声前缀。接收端仅使用已收到的块尺度和每个实分量的噪声估计。
                sigma = scales.new_full((len(scales), 1), noise_std)
                noise = torch.cat((sigma, torch.log1p(scales[:, :layer] * sigma)), -1)
            delta = decoder(value, snr, graph=graph, active=active, previous=previous, noise_features=noise)
        elif increments and layer > 1:
            # q2 只读自身增量，q3 可重新决定如何使用 q2 和 q3 的修正。两路均按原块尺度还原。
            scale = gains[:, None, self.prefix_widths[1]:]
            own, peer = zip(*increments[:layer-1])
            parts = torch.cat((torch.cat(own, -1)*scale, torch.cat(peer, -1)*scale), -1)
            hidden = torch.nn.functional.linear(parts, decoder.repair_projection)
            delta = decoder(value, snr, input_delta=hidden)
        elif pair is None:
            delta = decoder(value, snr)
        else:
            delta = pair.transform(decoder(value, snr, pair.high))
        return previous + delta.masked_fill(~active[..., None], 0)

    def sender_advance(self, *args, **kwargs):
        return self.advance(*args, **kwargs)

    def advance_spatial(self, signal, scales, completed, q, snr, graph, sigma, *,
                        mode='full', focus=None, prefix_trace=None):
        """两端共享逐层递推。发送端只用自己生成的无噪声前缀。"""
        layer = len(completed) + 1
        previous = completed[-1] if completed else signal.new_zeros(*q.shape, self.cfg.latent_dim)
        core = self.advance(layer, signal, scales, previous, q >= layer, snr)
        result = spatial_increment(self.attribute_context[layer-1], completed, core, q, graph, sigma,
                                   mode=mode, focus=focus, prefix_trace=prefix_trace)
        return result, core

    @torch.no_grad()
    def mean_q1_recovery(self, signal, scales, active, snr, first_block):
        """Integrate the frozen q1 decoder over local AWGN, independent of delivery RNG."""
        samples = self.layer_config.q2_proxy_samples
        if samples < 1:
            raise ValueError('positive q2 proxy sample count required')
        generator = torch.Generator(device=signal.device)
        draws = []
        for index in range(len(signal)):
            generator.manual_seed(Q2_PROXY_SEED + first_block + index)
            zeros = signal.new_zeros(samples, *signal.shape[1:])
            draws.append(channel(zeros, snr, 'awgn', generator))
        noise = torch.stack(draws, dim=1)
        previous = signal.new_zeros(*active.shape, self.cfg.latent_dim)
        total = torch.zeros_like(previous)
        for sample in noise.unbind():
            total.add_(self.advance(1, signal + sample, scales, previous, active, snr))
        return total / samples

    def encode(self, y, q, snr, *, first_block=0, q2_proxy=None, xyz=None, q2_adjust=None, graph=None,
               encoding_details=None, source_attributes=None, delivery_plan=None, track_prefix=False):
        """Encode a fixed delivery plan; each layer uses its actual donors.

        Progressive reception caps this plan at a layer boundary. It preserves
        all earlier donor sets, scales and symbols. A new allocation map is a
        new delivery plan and may legitimately require re-encoding.
        """
        validate_tiers(q, self.layer_config.layer_count)
        active = q > 0
        if self.layer_config.cooperative_through and q2_adjust is not None:
            raise ValueError('共享增强段已在信道内编码')
        if y.shape != (*q.shape, self.cfg.latent_dim) or not torch.isfinite(y[active]).all():
            raise ValueError('invalid semantic latent')
        highest = int(q.max())
        if highest == 0:
            return y[..., :0], y.new_empty(len(q), 0)
        y = y.masked_fill(~active[..., None], 0)
        if q2_proxy is not None:
            if not self.layer_config.q2_proxy_samples or q2_proxy.shape != y.shape:
                raise ValueError('cached q1 estimate does not match the sender')
            q2_proxy = q2_proxy.to(y)
        proxy = torch.zeros_like(y)
        states = []
        if self.attribute_context is not None and graph is None:
            graph = neighborhood(self.neighbor, xyz, active)
        segments, scales, proxy_segments = [], [], []
        for j in range(1, highest+1):
            donors = q >= j
            estimate = q2_proxy if j == 2 and q2_proxy is not None else proxy
            if graph is None:
                inputs = y if j == 1 else torch.cat((y, (y-estimate).detach()), -1)
            else:
                sender = self.attribute_context[j-1].sender
                if j == 1:
                    inputs = y + sender([y], active.long(), graph, 10**(-snr/20)/math.sqrt(2))
                else:
                    prior = q.clamp_max(j-1)
                    plan_tiers = q.clamp_max(2) if self.layer_config.q2_sender_final_tiers and j == 2 else None
                    prediction = estimate + sender(states, prior, graph, 0., planned_tiers=plan_tiers)
                    inputs = torch.cat((y, y - prediction), -1)
            if j == 3 and self.matcher is not None:
                pair = self.matcher.layout(xyz, q)
                raw = self.encoders[j-1](pair.transform(inputs), snr, pair.high)
            elif j == 1 and self.direction_sender is not None:
                raw, hidden = self.encoders[0](inputs, snr, graph=graph, active=donors,
                                               previous=None, return_hidden=True)
            elif self.layer_config.spatial_content:
                raw = self.encoders[j-1](inputs, snr, graph=graph, active=donors,
                                         previous=states[-1] if states else None)
            else:
                raw = self.encoders[j-1](inputs, snr)
            if j == 2 and q2_adjust is not None:
                # 新旧分量共用原来的符号槽、功率归一化和块尺度。
                raw = q2_adjust(raw, y, estimate, q, graph, snr)
            if 2 <= j <= self.layer_config.cooperative_through:
                raw = self.attribute_context[j-1].cooperation.encode(raw, y, estimate, q, graph, snr)
            power = self.symbol_power[j-1] if self.symbol_power is not None else None
            if power is not None:
                raw = power.amplify(raw, donors)
            signal, gain = normalize_segment(raw, donors, self.layer_config.power_floor)
            if j == 1 and self.layer_config.q1_layout != 'plain':
                signal = q1_symbol_layout.organize(signal, donors, self.layer_config.q1_layout,
                                                   getattr(self, 'q1_power_progress', None))
            if j == 1 and self.direction_sender is not None:
                signal = self.direction_sender(source_attributes, y, hidden, signal, graph, donors,
                                               snr, encoding_details)
            segments.append(signal)
            scales.append(gain)
            if j < highest:
                # 高档渲染反馈同时追踪低档更新对发送端增强残差的影响。保留重放首遍的 no_grad。
                with torch.set_grad_enabled(track_prefix and torch.is_grad_enabled()):
                    if j == 1 and self.layer_config.q2_proxy_samples:
                        if q2_proxy is None:
                            q2_proxy = self.mean_q1_recovery(signal, gain[:, None], donors, snr, first_block)
                        if highest == 2:
                            continue
                    # Higher enhancement layers still simulate their noiseless decoder prefix.
                    if power is not None:
                        proxy_segments.append(power.recover(signal, gain, 0.))
                    prefix = proxy_segments if self.symbol_power is not None else segments
                    if self.layer_config.spatial_prefix:
                        proxy, _ = self.advance_spatial(torch.cat(prefix, -1), torch.stack(scales, 1),
                                                        states, q.clamp_max(j), snr, graph, 0.)
                        states.append(proxy)
                        continue
                    previous = states[-1] if states else proxy
                    proxy = self.sender_advance(j, torch.cat(prefix, -1), torch.stack(scales, 1), previous, donors, snr,
                                                graph=graph)
                    if graph is not None:
                        states.append(proxy)
                        observations = None
                        if 2 <= j <= self.layer_config.cooperative_through:
                            clean = torch.cat(prefix, -1)
                            observations = (clean, clean, torch.stack(scales, 1))
                        proxy = received_context(self.attribute_context, states, q.clamp_max(j), graph, 0.,
                                                 observations=observations, simulate=True)
        # 发送端在保护前的坐标系中模拟无噪声前缀。每个增量独立变换，零槽仍为零。
        if self.protection is not None:
            if encoding_details is not None:
                encoding_details['canonical'] = torch.cat(segments, -1)
            if self.layer_config.joint_direction:
                from .joint_direction import transform
                if delivery_plan is not None and not torch.equal(delivery_plan.clamp_max(highest), q):
                    raise ValueError('保护分组与截断前缀的原始交付计划不一致')
                segments = transform(self.protection, segments, q if delivery_plan is None else delivery_plan,
                                     details=encoding_details)
            elif self.layer_config.sensitive_subspace:
                segments[0] = self.protection[0](segments[0], graph, active, snr)
                if encoding_details is not None:
                    encoding_details['direction_graph'] = graph
            else:
                segments = [layer(z) for layer, z in zip(self.protection, segments)]
        signal = torch.cat(segments, -1)
        gains = torch.stack(scales, 1)
        return signal, gains

    def undo_protection(self, signal, *, graph=None, active=None, snr=None, plan=None, variance=None, details=None):
        if self.protection is None or not signal.shape[-1]:
            return signal
        if self.layer_config.sensitive_subspace:
            cut = self.prefix_widths[1]
            restored = self.protection[0](signal[..., :cut], graph, active, snr, inverse=True)
            return torch.cat((restored, signal[..., cut:]), dim=-1)
        count = self.prefix_widths.index(signal.shape[-1])
        parts = signal.split(self.segment_widths[:count], dim=-1)
        if self.layer_config.joint_direction:
            from .joint_direction import transform
            if plan is None or variance is None:
                raise ValueError('逆变换需要本次交付的档位布局和接收端噪声方差')
            return torch.cat(transform(self.protection, parts, plan, variance, details), dim=-1)
        return torch.cat([layer.inverse(z) for layer, z in zip(self.protection, parts)], -1)

    def receive(self, received, scales, q, xyz, snr, *, neighbor=True, noise_variance=None, wire_target=None,
                wire_details=None, context_mode='full', context_focus=None, prefix_trace=None, graph=None,
                delivery_plan=None):
        validate_tiers(q, self.layer_config.layer_count)
        highest = int(q.max())
        if (received.shape != (*q.shape, self.prefix_widths[highest]) or
                scales.shape != (len(q), highest) or not torch.isfinite(scales).all() or
                (scales <= 0).any()):
            raise ValueError('received prefix or scale layout mismatch')
        if highest == 0:
            empty = received.new_zeros(*q.shape, self.cfg.latent_dim)
            return empty, empty
        available = self.symbol_mask(q, received.shape[-1])
        if not torch.isfinite(received[available]).all():
            raise ValueError('nonfinite received symbol')
        signal = received.masked_fill(~available, 0)
        if self.protection is not None:
            if graph is None and self.layer_config.sensitive_subspace:
                graph = neighborhood(self.neighbor, xyz, q > 0)
            if delivery_plan is not None and not torch.equal(delivery_plan.clamp_max(highest), q):
                raise ValueError('收到的前缀与交付计划不一致')
            signal = self.undo_protection(signal, graph=graph, active=q > 0, snr=snr,
                                          plan=q if delivery_plan is None else delivery_plan,
                                          variance=10**(-snr/10)/2 if noise_variance is None else noise_variance,
                                          details=wire_details)
            if wire_details is not None:
                wire_details['canonical_received'] = signal
        if self.symbol_power is not None:
            if noise_variance is None:
                noise_variance = 10**(-snr/10)/2
            signal = torch.cat([
                power.recover(signal[..., lo:hi], scales[:, i], noise_variance)
                for i, (power, lo, hi) in enumerate(zip(
                    self.symbol_power[:highest], self.prefix_widths, self.prefix_widths[1:]))
            ], -1).masked_fill(~available, 0)
        increments = [] if self.layer_config.separate_repairs else None
        observed = signal
        if graph is None and self.layer_config.message_mode == MODE:
            graph = neighborhood(self.neighbor, xyz, q > 0)
        noise_std = 0.
        if self.wire_repair is not None:
            variance = 10**(-snr/10)/2 if noise_variance is None else noise_variance
            noise_std = math.sqrt(variance)
            signal = self.wire_repair(self, observed, scales, q, xyz, noise_std, wire_target,
                                      wire_details, increments=increments, graph=graph)
            if wire_details is not None:
                wire_details['restored'] = signal
        if graph is None and self.attribute_context is not None and (neighbor or self.layer_config.spatial_content):
            graph = neighborhood(self.neighbor, xyz, q > 0)
        if self.layer_config.spatial_prefix and neighbor:
            completed = []
            for _ in range(highest):
                result, core = self.advance_spatial(signal, scales, completed, q, snr, graph,
                    math.sqrt(variance), mode=context_mode, focus=context_focus, prefix_trace=prefix_trace)
                completed.append(result)
            # core 已继承前面各层的完整恢复，仅缺当前层增量。
            return result, core
        decoder_input = signal
        if increments:
            # q1 仍按原路径修复。增强段的实际观测和两种修正分别进入信道解码器。
            cut = self.prefix_widths[1]
            decoder_input = torch.cat((signal[..., :cut], observed[..., cut:]), -1)
        previous = signal.new_zeros(*q.shape, self.cfg.latent_dim)
        states = []
        for j in range(1, highest+1):
            pair = self.matcher.layout(xyz, q) if j == 3 and self.matcher is not None else None
            previous = self.advance(j, decoder_input, scales, previous, q >= j, snr, pair=pair,
                                    increments=increments, graph=graph, noise_std=noise_std)
            if self.attribute_context is not None:
                states.append(previous)
        core = previous
        if neighbor and self.attribute_context is not None:
            variance = 10**(-snr/10)/2 if noise_variance is None else noise_variance
            parts = (wire_details.setdefault('tier_messages', []) if self.layer_config.message_mode == MODE
                     and wire_details is not None and not self.training and not torch.is_grad_enabled() else None)
            previous = received_context(self.attribute_context, states, q, graph, math.sqrt(variance),
                                        mode=context_mode, focus=context_focus, prefix_trace=prefix_trace,
                                        observations=(signal, observed if self.protection is not None else received,
                                                      scales), parts=parts)
        if neighbor and self.q1_receiver is not None:
            # Select by original block so batching a uniform and a mixed block cannot change either.
            ids = (q.amax(1) == 1).nonzero(as_tuple=True)[0]
            if ids.numel():
                pad = self.prefix_widths[-1]-signal.shape[-1]
                correction = self.q1_receiver(core[ids], torch.nn.functional.pad(signal[ids], (0, pad)),
                    torch.nn.functional.pad(available[ids], (0, pad)), xyz[ids], q[ids] > 0, snr)
                previous = previous.index_add(0, ids, correction)
        if neighbor and bool(self.neighbor_enabled):
            mixed = None
            if self.layer_config.neighbor_mixed_only:
                mixed = ((q > 0) & (q < q.amax(dim=1, keepdim=True))).any(dim=1)
                # During replay, even a uniform batch needs a zero-gradient path.
                if not self.neighbor.training and not mixed.any():
                    return previous, core
            pad = self.prefix_widths[-1]-signal.shape[-1]
            correction = self.neighbor(core,
                torch.nn.functional.pad(signal, (0, pad)),
                torch.nn.functional.pad(available, (0, pad)), xyz, q > 0, snr)
            if mixed is None:
                previous = previous + correction
            else:
                previous = torch.where(mixed[:, None, None], core + correction, previous)
        return previous, core

    def symbol_mask(self, q, width):
        lengths = torch.as_tensor(self.prefix_widths, device=q.device)[q]
        return torch.arange(width, device=q.device) < lengths[..., None]

    @staticmethod
    def transmit(z, snr, *, noiseless=False, generator=None, chunks=None):
        # Keep all prefixes and both rate tables paired to the same noise slots.
        if noiseless:
            return z
        if chunks is not None:
            # CUDA 随机序列与发起抽样的形状有关，仍按每个原批次抽取完整噪声。
            return torch.cat([LayeredAttributeCodec.transmit(part, snr, generator=generator)
                              for part in z.split(chunks)])
        noise = channel(z.new_zeros(*z.shape[:-1], EIGHT_RATES[-1], 2), snr,
                        'awgn', generator).flatten(-2)
        return z + noise[..., :z.shape[-1]]

    def decode_received(self, latent, q, xyz, variance, *, graph=None, separate=False):
        if self.delivery_decoder is None:
            if separate:
                raise ValueError('分离覆盖损失需要条件语义解码器')
            return self.semantic.decode(latent, q > 0, xyz)
        if graph is None:
            graph = neighborhood(self.neighbor, xyz, q > 0)
        return self.delivery_decoder(self.semantic, latent, q, xyz, graph, variance, separate=separate)

    def forward_cached(self, features, y, q, snr, *, noiseless=False, generator=None, neighbor=True,
                       condition_snr=None, first_block=0, q2_proxy=None, channel_noise=None,
                       surface_batch=None, q1_chunks=None, render_chunks=None, eval_chunks=None,
                       prefix_feedback=False, separate_coverage=False):
        if q1_chunks is not None:
            if render_chunks is not None or self.active_stage != 1:
                raise ValueError('q1 合批仅用于第一档')
            render_chunks = q1_chunks
        condition = snr if condition_snr is None else condition_snr
        side = delivered_positions(features[..., :3], q, self.cfg)
        # 这里同一批次收发共享 XYZ16。独立收包（含坐标 JSCC）始终从实际收到的坐标重建图。
        shared = {}
        if (self.layer_config.message_mode == MODE or self.layer_config.spatial_variant == 'surface'
                or self.layer_config.sensitive_subspace
                or surface_batch is not None or render_chunks is not None or self.delivery_decoder is not None):
            graph = neighborhood(self.neighbor, side, q > 0)
            shared['graph'] = graph
            if surface_batch is not None:
                from .surface_geometry import fit_planes
                graph.planes = surface_batch.get('planes')
                if graph.planes is None:
                    graph.planes = surface_batch['planes'] = fit_planes(graph)
        details = {}
        if prefix_feedback:
            if self.active_stage not in (1, 2) or int(q.max()) <= self.active_stage or not self.layer_config.spatial_content:
                raise ValueError('高档反馈需要固定的后续增强层和可训练的低档前缀')
            shared['track_prefix'] = True
        z, scales = self.encode(y, q, condition, first_block=first_block, q2_proxy=q2_proxy, xyz=side,
                                encoding_details=details, source_attributes=features[..., 3:59], **shared)
        shared.pop('track_prefix', None)
        if render_chunks is not None and not noiseless:
            tier = self.active_stage
            levels = tier if isinstance(tier, tuple) else (tier,)
            if (not levels or any(j not in (1, 2, 3) for j in levels)
                    or self.wire_repair is None or not self.wire_repair.training
                    or self.wire_repair.mode != 'full' or (not prefix_feedback and z.size(-1) != self.prefix_widths[max(levels)])
                    or generator is not None or channel_noise is not None):
                raise ValueError('按原批次重放噪声和修复掩码需要逐档训练')
            # 合批只改变并行粒度。每个原批次依次抽 AWGN、邻居截断和跳过修复的掩码。
            parts, masks = [], {j: [] for j in levels}
            for part, layout in zip(z.split(render_chunks), q.split(render_chunks)):
                parts.append(self.transmit(part, snr))
                for j in levels:
                    masks[j].append(self.wire_repair.training_masks(self, layout, j, self.prefix_widths[j]))
            received = torch.cat(parts)
            details['tier_masks'] = {j: tuple(torch.cat(group) for group in zip(*rows))
                                     for j, rows in masks.items()}
            details['render_chunks'] = render_chunks
        elif channel_noise is None:
            received = self.transmit(z, snr, noiseless=noiseless, generator=generator, chunks=eval_chunks)
        else:
            if (noiseless or generator is not None or channel_noise.shape[:-1] != q.shape
                    or channel_noise.shape[-1] < z.shape[-1]):
                raise ValueError('paired noise must cover the original block and transmitted prefix')
            received = z + channel_noise[..., :z.shape[-1]]
        receiver_options = {}
        if surface_batch is not None:
            details.update(surface_graph=graph, surface_xyz=side.detach()*self.neighbor.scene_span)
        if self.wire_repair is not None:
            receiver_options.update(wire_target=None if prefix_feedback else details.get('canonical', z),
                                    wire_details=details)
            details['transmitted'] = z
        if self.symbol_power is not None or self.wire_repair is not None or self.attribute_context is not None:
            receiver_options['noise_variance'] = 0. if noiseless else 10**(-snr/10)/2
        yh, core = self.receive(received, scales, q, side, condition, neighbor=neighbor, **receiver_options, **shared)
        pred = self.decode_received(yh, q, side, receiver_options.get('noise_variance'),
                                    graph=shared.get('graph'), separate=separate_coverage)
        if separate_coverage:
            pred, details['coverage_prediction'] = pred
        mask = self.symbol_mask(q, z.shape[-1])
        energy = z.square().masked_fill(~mask, 0)
        if render_chunks is not None and (isinstance(self.active_stage, tuple) or self.active_stage > 1):
            # 与未合批的整场记录一致，先按复符号数求功率，再按原批保留点数加权。
            stats = torch.stack((energy.sum((1, 2)), mask.sum((1, 2)) / 2, (q > 0).sum(1)), -1)
            total, symbols, kept = torch.stack([b.sum(0) for b in stats.split(render_chunks)]).unbind(1)
            power = (total / symbols.clamp_min(1) * kept).sum() / kept.sum()
        else:
            power = energy.sum() / (mask.sum()/2).clamp_min(1)
        return pred, yh, dict(core=core, scales=scales, received=received, transmitted_power=power, **details)


def configure_stage(model, stage, lr, *, train_semantic=False):
    neighbor_stage = model.layer_config.layer_count+1
    if ((stage != 'joint' and stage not in range(1, neighbor_stage+1)) or
            not math.isfinite(lr) or lr <= 0):
        raise ValueError(f'joint or stage 1..{neighbor_stage} and positive LR required')
    if train_semantic and stage not in range(1, neighbor_stage):
        raise ValueError('semantic adaptation requires one active channel tier')
    model.requires_grad_(False)
    for p in model.parameters():
        p.grad = None
    if stage == 'joint':
        modules = (model.encoders, model.decoders)
        if model.symbol_power is not None:
            modules += (model.symbol_power,)
    elif stage == neighbor_stage:
        modules = (model.neighbor,)
    else:
        modules = (model.encoders[stage-1], model.decoders[stage-1])
        if model.symbol_power is not None:
            modules += (model.symbol_power[stage-1],)
    if model.wire_repair is not None and stage != neighbor_stage:
        modules += (model.wire_repair.layers if stage == 'joint' else model.wire_repair.layers[stage-1],)
    if model.protection is not None and (stage == 'joint' or stage <= len(model.protection)):
        modules += (model.protection if stage == 'joint' else model.protection[stage-1],)
    if model.direction_sender is not None and stage in ('joint', 1):
        modules += (model.direction_sender,)
    if model.attribute_context is not None and stage != neighbor_stage:
        modules += (model.attribute_context if stage == 'joint' else model.attribute_context[stage-1],)
    for module in modules:
        module.requires_grad_(True)
    model.semantic.requires_grad_(train_semantic)
    model.train_semantic = train_semantic
    model.neighbor_enabled.fill_(stage == neighbor_stage)
    model.active_stage = stage
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)


def frozen_digest(model):
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    if model.active_stage == 1:
        names.add('q1_power_progress')
    if model.symbol_power is not None:
        for i, power in enumerate(model.symbol_power):
            if power.strength_logit is not None and power.strength_logit.requires_grad:
                names.update((f'symbol_power.{i}.mean', f'symbol_power.{i}.second_moment'))
    return state_digest({k: v for k, v in model.state_dict().items() if k not in names and k != 'neighbor_enabled'})
