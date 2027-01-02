"""Fresh progressive channel training with a frozen completed semantic model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import tarfile
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from .attribute_context_layout import context_visits, masked_batch, sample_layout, scene_layout
from .attribute_neighborhood import MESSAGE_WIDTHS
from .channel_supervision_controls import color_directions
from .channel_host_memory import ChannelHost
from .cli import device_for, seed_all
from .data import read_ply, to_raw
from .local_response import local_response_loss
from .modular_checkpoint import capture_rng, restore_rng
from .modular_experiment import json_write
from .multiscene import manifest
from .optimization import preserved_rng
from .perceptual_metrics import LPIPSEvaluator
from .perceptual_objective import PerceptualImageObjective, PerceptualMultiViewRenderTask
from .position_delivery import MORTON_XYZ, delivered_positions
from .progressive_attribute_channel import (EIGHT_FAMILY, EIGHT_RATES, THREE_RATES, LayerConfig,
    LayeredAttributeCodec, load_semantic_slot, configure_stage, frozen_digest, spatial_batches, state_digest)
from .progressive_attribute_evaluation import assess, decode_cached, layout_for
from .progressive_attribute_supervision import EQUAL_WEIGHTS, FIELDS, WEIGHTS, fit_color_scales, grouped_objective
from .progressive_shape_supervision import ShapeRenderTask, ShapeTeacher
from .q1_content_gate import GatedQ1Encoder
from .refinement_views import RefinementViewCycle
from .render_objective import spaced_indices
from .render_validation import append_json
from .semantic_attribute_codec import PRIVATE_ONLY, fit_loss_scales, render_geometry_batches
from .semantic_attribute_metrics import directions_for
from .successive_multiscene_inputs import make_scene
from .training import full_scene_step
from . import tier_messages

FAMILY = EIGHT_FAMILY


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--semantic-checkpoint', help='completed semantic attribute codec final.pt; required to train')
    p.add_argument('--out', required=True)
    p.add_argument('--manifest', help='relocated PLY/photo paths; scene fingerprints and camera split must match')
    p.add_argument('--xyz-compression', choices=(MORTON_XYZ, 'delta_zlib'),
                   help='指定 XYZ16 无损封装以复现历史开销，新训练默认使用 Morton-XOR')
    p.add_argument('--train-scenes', nargs='+', help='ordered subset of training scenes from the semantic checkpoint')
    p.add_argument('--attribute-context', action='store_true',
                   help='train per-attribute transmitter/receiver context on uniform and masked mixed layouts')
    p.add_argument('--stable-context-render', action='store_true',
                   help='use covariance gradients and bounded native tile sorting for the attribute-context experiment')
    p.add_argument('--q2-sender-layout-from', metavar='Q1_CHECKPOINT',
                   help='fork a completed q1 context checkpoint; condition q2 sender messages on planned neighbor tiers')
    p.add_argument('--cooperative-from', metavar='PREVIOUS_LAYER',
                   help='从上一档渲染结束的权重开始，在当前增强段内训练邻居残差协同')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--three-tier-scratch', action='store_true',
                   help='8/24/48 symbols with frozen prefixes and a completed private128 semantic checkpoint')
    mode.add_argument('--three-tier-joint', action='store_true',
                   help='8/24/48 symbols with equally weighted joint channel training and frozen private128 semantics')
    p.add_argument('--grouped-attribute-supervision', action='store_true',
                   help='use the four tier-weighted attribute losses in both training phases of --three-tier-scratch')
    p.add_argument('--equal-attribute-weights', action='store_true',
                   help='give each of the four normalized grouped losses weight 0.25 at every tier')
    p.add_argument('--grouped-latent-supervision', action='store_true',
                   help='use --latent-weight and --attribute-weight with the grouped losses in both phases')
    p.add_argument('--q1-content-gate', action='store_true',
                   help='train and evaluate only q1 from scratch with a transmitter content gate')
    p.add_argument('--q1-shape-supervision', action='store_true',
                   help='train only q1 with visible ellipse coverage and shape-only rendering on its AWGN output')
    p.add_argument('--symbol-power', choices=('none', 'amplitude', 'matched'), default='none',
                   help='learn symbol gains with either inverse scaling or a matched linear receiver')
    p.add_argument('--wire-repair', action='store_true',
                   help='jointly train the current transmitter, receiver and pre-decoder symbol repair')
    p.add_argument('--repaired-prefix', action='store_true',
                   help='q2、q3 码字修复同时读取原始观测与前面各段的接收端修正量')
    p.add_argument('--repaired-prefix-from', metavar='Q1_CHECKPOINT',
                   help='继承原版 q1 渲染末步，从 q2 开始训练前缀修复')
    p.add_argument('--separate-repairs-from', metavar='Q1_CHECKPOINT',
                   help='继承 q1，增强层解码器分别投影带噪观测、逐点修正和邻域修正')
    p.add_argument('--spatial-prefix-from', metavar='Q1_CHECKPOINT',
                   help='继承基线 q1，收发两端逐层传递完成属性邻域恢复的状态')
    p.add_argument('--spatial-content', action='store_true',
                   help='在各段信道收发残差块内结合点特征、邻居与 SNR')
    p.add_argument('--spatial-variant', choices=('base', 'noise', 'split', 'own_skip', 'surface'), default='base',
                   help='noise 显式噪声估计，split 分开自身与邻居，own_skip 限制直连，surface 加入切平面偏置')
    p.add_argument('--sensitive-subspace', action='store_true',
                   help='双分支 q1 从预训练起按高斯预测保护方向，每次监督都重新校准梯度')
    p.add_argument('--direction-head-only', action='store_true',
                   help='方向辅助损失只更新方向头，主重建损失仍更新完整信道收发器')
    p.add_argument('--pause-after-q1-bootstrap', action='store_true',
                   help='在 q1 预训练末步验证后保存并暂停，续训时移除此选项')
    p.add_argument('--joint-direction', action='store_true',
                   help='三档双分支 G2 从头训练，在线学习统一倍率的方向保护')
    p.add_argument('--profile-joint', action='store_true', help='在真实输入上计时，保持权重和 RNG 状态')
    p.add_argument('--joint-profile', type=Path, help='本机各档执行分片的实测记录')
    p.add_argument('--stop-after-tier', type=int, choices=(1, 2), help='封存当前档后释放显卡执行坐标 JSCC 验证')
    p.add_argument('--directional-protection', action='store_true',
                   help='双分支收发器逐段等能量保护，在带噪渲染更新时抽取方向监督')
    p.add_argument('--dynamic-direction-from', metavar='Q1_BOOTSTRAP',
                   help='继承逐点等能量 q1 预训练存档，每两次带噪渲染动态校准一次方向梯度')
    p.add_argument('--block-directional-power', action='store_true',
                   help='可逆方向保护在同一原始块、同一增量段内跨高斯调配能量')
    p.add_argument('--q1-render-groups', type=int, default=1,
                   help='一次并行处理的原始批次数，仅用于方向保护 q1 整场渲染')
    p.add_argument('--spatial-render-groups', type=int, default=1,
                   help='空间交互和局部几何监督的整场合批数，保持原始块、采样顺序和损失权重')
    p.add_argument('--spatial-eval-groups', type=int, default=1,
                   help='空间交互模型验证和测试的合批数，分帧仍按原始批次')
    p.add_argument('--surface-consistency', action='store_true',
                   help='只在训练时监督源高斯的切向覆盖和局部法向厚度')
    p.add_argument('--channel-prefix-feedback', action='store_true',
                   help='将三档渲染周期一分为二，在三档建好后引入高档反馈，混档只更新当前层属性邻域')
    p.add_argument('--split-q1-prediction-from', metavar='INITIAL_03',
                   help='继承三档第一轮渲染存档，第二轮让发送端单独学习 q1 的邻域预测')
    p.add_argument('--nested-from', metavar='INITIAL_03', help='从三档中点继续嵌套混档反馈')
    p.add_argument('--layout-archive', help='固定的分配训练记录目录')
    p.add_argument('--nested-reference', help='同名单配对验证使用的共享组最终信道权重')
    p.add_argument('--wire-recalibrate-from', metavar='Q1_CHECKPOINT',
                   help='继承内部空间交互组 q1，q2、q3 分别在首次预训练验证步重新校准一次码字监督')
    p.add_argument('--low-modulation-from', metavar='Q1_CHECKPOINT',
                   help='继承内部空间交互组 q1，低档邻居只调制当前点的新增量')
    p.add_argument('--noise-render-feedback', action='store_true',
                   help='内部空间交互组在抽取的 AWGN 渲染步骤根据局部新增失真调整 RGB 权重')
    p.add_argument('--render-contrast', choices=('tx', 'rx', 'tx_multi'),
                   help='tx 监督发送码距，rx 监督接收方差与细节，tx_multi 用带噪渲染的多候选判别监督发送端')
    p.add_argument('--contrast-reference', help='冻结的内部空间交互组权重，仅用于构造训练扰动')
    p.add_argument('--message-mode', choices=tuple(MESSAGE_WIDTHS), default='scalar12',
                   help='分组属性邻域。tier_heads32 与 --spatial-content 同用，分段聚合四头消息')
    p.add_argument('--through-tier', type=int, choices=(1, 2, 3),
                   help='train and test through this uniform tier in a three-tier scratch run')
    p.add_argument('--bootstrap-steps', type=int,
                   help='total per layer across training scenes (500 eight-tier, 8000 three-tier)')
    p.add_argument('--render-steps', type=int, help='updates per layer (500 for grouped attributes or q1 shape, 250 otherwise)')
    p.add_argument('--bootstrap-finite-steps', type=int, default=0,
                   help='additional finite-noiseless updates interleaved into each bootstrap phase')
    p.add_argument('--render-finite-steps', type=int, default=0,
                   help='additional finite-noiseless updates interleaved into each render phase')
    p.add_argument('--neighbor-steps', type=int,
                   help='mixed-layout receiver-only updates (200 eight-tier, 0 three-tier)')
    p.add_argument('--bootstrap-lr', type=float, default=1e-4)
    p.add_argument('--render-lr', type=float, default=1e-5)
    p.add_argument('--neighbor-lr', type=float, default=1e-5)
    p.add_argument('--latent-weight', type=float, default=1.)
    p.add_argument('--attribute-weight', type=float, default=.01)
    p.add_argument('--local-response-weight', type=float, default=0.,
                   help='weight of isolated Gaussian RGB response MSE against the frozen clean decode')
    p.add_argument('--ssim-weight', type=float, default=1/3)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--views-per-step', type=int, default=32)
    p.add_argument('--validate-every', type=int, default=250)
    p.add_argument('--record-symbol-diagnostics', action='store_true',
                   help='record per-symbol power, covariance rank and attribute errors at evaluation')
    p.add_argument('--save-every', type=int, help='latest checkpoint interval (50 eight-tier, 250 three-tier)')
    p.add_argument('--trials', type=int, default=4)
    p.add_argument('--snr', type=float, default=10.)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--memory-fraction', type=float, help='共享显卡时限制本进程的 PyTorch 显存分配比例')
    p.add_argument('--digital-python', default=str(Path.home()/'miniforge3/envs/gs_digital/bin/python'))
    p.add_argument('--digital-device', default='cuda')
    p.add_argument('--lpips', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p


def schedule(args, layers):
    rows = []
    stages = ('joint',) if args.three_tier_joint else range(1, layers+1)
    for layer in stages:
        for kind, noisy, clean, lr in (
                ('bootstrap', args.bootstrap_steps, args.bootstrap_finite_steps, args.bootstrap_lr),
                ('render', args.render_steps, args.render_finite_steps, args.render_lr)):
            row = dict(stage=layer, phase=kind, steps=noisy+clean, lr=lr)
            if clean:
                row.update(awgn_steps=noisy, finite_noiseless_steps=clean)
            if args.attribute_context:
                n = len(args.train_scenes)
                if noisy % n or clean % n:
                    raise ValueError('uniform budgets must divide evenly among the selected scenes')
                visits = context_visits(noisy//n, clean//n)
                row.update(steps=n*len(visits), uniform_awgn_steps=noisy, uniform_finite_steps=clean,
                           mixed_awgn_steps=n*((noisy//n)//4), mixed_finite_steps=n*((clean//n)//4))
                row['awgn_steps'] = noisy + row['mixed_awgn_steps']
                row['finite_noiseless_steps'] = clean + row['mixed_finite_steps']
            rows.append(row)
    if args.neighbor_steps:
        rows.append(dict(stage=layers+1, phase='neighbor', steps=args.neighbor_steps, lr=args.neighbor_lr))
    if getattr(args, 'channel_prefix_feedback', False):
        from .channel_prefix_training import split_schedule
        return split_schedule(rows, args)
    return rows


def surface_protocol():
    return dict(target='source PLY', fit='two-pass weighted PCA on delivered coordinates',
                terms=['tangential coverage', 'local mean log normal radius'],
                gradient_ratio=.1, calibration='median per tier on recovered latent before first update')


def validate_settings(args):
    if args.nested_reference and not args.nested_from:
        raise ValueError('同名单对照需要嵌套训练')
    if bool(args.nested_from) != bool(args.layout_archive) or (args.nested_from and
            (not args.channel_prefix_feedback or args.split_q1_prediction_from or args.snr != 10)):
        raise ValueError('嵌套训练需要共享参数、10 dB、高档反馈、三档中点和布局目录')
    if args.split_q1_prediction_from and not args.channel_prefix_feedback:
        raise ValueError('独立 q1 前缀预测需要 --channel-prefix-feedback')
    if (args.profile_joint or args.joint_profile or args.stop_after_tier) and not args.joint_direction:
        raise ValueError('分阶段验收和吞吐测量需要 --joint-direction')
    if args.joint_direction and (not args.three_tier_scratch or args.through_tier or args.directional_protection
            or args.spatial_variant != 'split' or not args.surface_consistency or not args.stable_context_render
            or not args.attribute_context or not args.wire_repair or not args.local_response_weight
            or not args.bootstrap_finite_steps or not args.render_finite_steps or args.views_per_step < 4):
        raise ValueError('统一方向保护需要三档双分支 G2、局部响应、有限符号轮换及至少四个视角')
    if min(args.spatial_render_groups, args.spatial_eval_groups) < 1 or (
            max(args.spatial_render_groups, args.spatial_eval_groups) > 1 and (
            not args.spatial_content or args.spatial_variant not in ('base', 'split')
            or args.message_mode != 'scalar12' or not args.three_tier_scratch
            or args.noise_render_feedback or args.wire_recalibrate_from or args.render_contrast
            or args.low_modulation_from or (args.directional_protection and not args.sensitive_subspace)
            or args.grouped_attribute_supervision
            or args.neighbor_steps)):
        raise ValueError('空间合批需要逐档训练的内部空间交互、双分支或局部几何监督组')
    if args.q1_render_groups < 1 or (args.q1_render_groups > 1 and (
            not args.directional_protection or args.through_tier != 1)):
        raise ValueError('渲染合批需要单独训练方向保护 q1，且合批数必须为正')
    if args.block_directional_power and not args.directional_protection:
        raise ValueError('块内调配需要 --directional-protection')
    if args.direction_head_only and not args.sensitive_subspace:
        raise ValueError('方向头单独接收辅助监督需要 --sensitive-subspace')
    if args.pause_after_q1_bootstrap and not args.sensitive_subspace:
        raise ValueError('该预训练暂停选项用于 q1 敏感方向对照')
    if args.sensitive_subspace and (not args.directional_protection or args.block_directional_power
            or args.dynamic_direction_from or args.through_tier != 1 or args.views_per_step < 4
            or not args.local_response_weight or args.spatial_render_groups != 1):
        raise ValueError('逐点方向学习需要从头训练等能量 q1、局部响应和四个训练视角，合批用 q1-render-groups')
    if args.dynamic_direction_from and (not args.directional_protection or args.block_directional_power
            or args.through_tier != 1 or args.views_per_step < 4):
        raise ValueError('动态方向监督需要逐点等能量 q1 和至少四个训练视角')
    if args.directional_protection and (args.spatial_variant != 'split' or not args.stable_context_render
            or not args.render_finite_steps or not args.bootstrap_finite_steps):
        raise ValueError('方向保护需要双分支内部交互、稳定渲染和两阶段有限符号轮换')
    if bool(args.render_contrast) != bool(args.contrast_reference):
        raise ValueError('渲染对比训练必须同时指定监督方式和冻结扰动参照')
    if args.render_contrast and (not args.three_tier_scratch or not args.spatial_content
            or args.message_mode != 'scalar12' or args.spatial_variant != 'base'
            or not args.stable_context_render or args.grouped_attribute_supervision
            or args.wire_recalibrate_from or args.low_modulation_from or args.noise_render_feedback
            or args.surface_consistency or args.views_per_step < 4 or args.snr != 10.
            or args.through_tier or not args.bootstrap_finite_steps or not args.render_finite_steps):
        raise ValueError('渲染对比实验使用 10 dB 内部空间交互基线和完整三档轮换')
    if getattr(args, 'surface_consistency', False) and (
            args.spatial_variant not in ('base', 'split') or not args.spatial_content or args.message_mode != 'scalar12'
            or args.noise_render_feedback or args.low_modulation_from or args.wire_recalibrate_from
            or args.directional_protection or args.grouped_attribute_supervision):
        raise ValueError('局部几何监督需要原版或双分支空间交互，从 q1 开始逐档训练')
    if args.low_modulation_from and (not args.spatial_content or args.message_mode != 'scalar12'
            or args.spatial_variant != 'base' or args.noise_render_feedback or args.wire_recalibrate_from
            or not args.stable_context_render or args.through_tier == 1):
        raise ValueError('跨档调制继承原版内部空间交互组的 q1，使用相同监督和渲染配置')
    if args.spatial_variant != 'base' and (not args.spatial_content or args.message_mode != 'scalar12'
            or args.noise_render_feedback or args.wire_recalibrate_from):
        raise ValueError('内部交互变体独立从 q1 训练，使用原版空间交互组的属性消息和监督')
    if args.wire_recalibrate_from and (not args.spatial_content or args.message_mode != 'scalar12'
            or args.noise_render_feedback or not args.stable_context_render or args.through_tier == 1
            or args.bootstrap_steps <= 500):
        raise ValueError('码字重校准需继承普通内部空间交互组的 q1，增强档预训练须超过首次验证步')
    if args.noise_render_feedback and (not args.spatial_content or args.message_mode != 'scalar12'
                                       or not args.stable_context_render or not args.render_finite_steps):
        raise ValueError('噪声反馈使用内部空间交互、原版属性消息、稳定渲染和有限符号轮换')
    if args.memory_fraction is not None and not 0 < args.memory_fraction <= 1:
        raise ValueError('显存分配比例应位于 (0, 1]')
    if args.spatial_content and (not args.attribute_context or not args.wire_repair
            or args.spatial_prefix_from or args.repaired_prefix or args.repaired_prefix_from
            or args.separate_repairs_from or args.q2_sender_layout_from or args.cooperative_from):
        raise ValueError('信道内部空间交互从 q1 重训，使用原版档间传递、属性邻域和码字修复')
    if args.spatial_prefix_from and (not args.attribute_context or not args.wire_repair
            or args.repaired_prefix or args.repaired_prefix_from or args.separate_repairs_from
            or args.q2_sender_layout_from or args.cooperative_from or args.through_tier == 1):
        raise ValueError('空间前缀实验从基线 q1 单独分支，需启用属性邻域和码字修复，至少训练到 q2')
    if args.separate_repairs_from and (not args.attribute_context or not args.wire_repair
            or args.repaired_prefix or args.q2_sender_layout_from or args.cooperative_from or args.through_tier == 1):
        raise ValueError('分离输入实验需要原版 q1、属性邻域和码字修复，至少训练到 q2')
    if args.repaired_prefix_from and not args.repaired_prefix:
        raise ValueError('--repaired-prefix-from 需要同时启用 --repaired-prefix')
    if args.repaired_prefix and (not args.attribute_context or not args.wire_repair
                                 or args.cooperative_from or args.q2_sender_layout_from or args.through_tier == 1):
        raise ValueError('前缀修复需要属性邻域与码字修复，至少覆盖 q2')
    if args.cooperative_from and (args.q2_sender_layout_from or not args.attribute_context
                                  or args.through_tier not in (2, 3)):
        raise ValueError('残差协同需要属性邻域模型和单独的目标增强档位')
    if args.q2_sender_layout_from and (not args.attribute_context or args.through_tier != 2):
        raise ValueError('q2 sender layout requires --attribute-context and --through-tier 2')
    if args.stable_context_render and not args.attribute_context:
        raise ValueError('stable context rendering requires the attribute-context experiment')
    if args.train_scenes and len(set(args.train_scenes)) != len(args.train_scenes):
        raise ValueError('training scene names must be unique')
    if args.attribute_context and (not args.three_tier_scratch or not args.wire_repair or not args.train_scenes or args.neighbor_steps
            or args.grouped_attribute_supervision or args.q1_shape_supervision or args.symbol_power != 'none'):
        raise ValueError('attribute context requires --wire-repair, --three-tier-scratch and named training scenes')
    if (args.symbol_power != 'none' or args.through_tier is not None or
            args.bootstrap_finite_steps or args.render_finite_steps) and (
            not args.three_tier_scratch or args.neighbor_steps or
            args.q1_shape_supervision or args.q1_content_gate):
        raise ValueError('symbol power, tier limits and finite rotation require ordinary three-tier scratch training')
    if args.wire_repair and (not args.three_tier_scratch or args.neighbor_steps or args.grouped_attribute_supervision
                             or args.q1_content_gate or args.q1_shape_supervision or args.symbol_power != 'none'):
        raise ValueError('wire repair requires the ordinary three-tier scratch channel')
    if min(args.bootstrap_finite_steps, args.render_finite_steps) < 0:
        raise ValueError('finite-noiseless budgets must be nonnegative')
    if args.q1_shape_supervision and (not args.three_tier_scratch or args.grouped_attribute_supervision
                                      or args.q1_content_gate or args.neighbor_steps or not args.local_response_weight):
        raise ValueError('q1 shape pilot requires the three-tier scratch local-response baseline')
    if not math.isfinite(args.local_response_weight) or args.local_response_weight < 0:
        raise ValueError('local response weight must be finite and nonnegative')
    if args.local_response_weight and (not args.three_tier_scratch or
                                         args.grouped_attribute_supervision or args.neighbor_steps):
        raise ValueError('local response requires the average-attribute three-tier scratch schedule')
    if args.equal_attribute_weights and not args.grouped_attribute_supervision:
        raise ValueError('--equal-attribute-weights requires --grouped-attribute-supervision')
    if args.grouped_latent_supervision and not args.grouped_attribute_supervision:
        raise ValueError('--grouped-latent-supervision requires --grouped-attribute-supervision')
    if args.grouped_attribute_supervision and not args.three_tier_scratch:
        raise ValueError('--grouped-attribute-supervision requires --three-tier-scratch')
    if args.q1_content_gate and (not args.grouped_attribute_supervision or args.neighbor_steps):
        raise ValueError('--q1-content-gate requires grouped attribute supervision and zero neighbor steps')
    if min(args.bootstrap_steps, args.render_steps, args.views_per_step, args.validate_every,
           args.save_every, args.trials, args.cpu_threads, args.hidden) < 1 or args.neighbor_steps < 0:
        raise ValueError('positive training/view/interval counts required')
    for key in ('bootstrap_lr', 'render_lr', 'neighbor_lr', 'latent_weight', 'attribute_weight', 'ssim_weight'):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            raise ValueError('positive finite '+key+' required')
    if not math.isfinite(args.snr):
        raise ValueError('finite SNR required')


def prepare(args):
    three = args.three_tier_scratch or args.three_tier_joint
    if args.bootstrap_steps is None:
        args.bootstrap_steps = 8000 if three else 500
    if args.render_steps is None:
        args.render_steps = 500 if args.grouped_attribute_supervision or args.q1_shape_supervision else 250
    if args.neighbor_steps is None:
        args.neighbor_steps = 0 if three else 200
    if args.save_every is None:
        args.save_every = 250 if three else 50
    validate_settings(args)
    cfg = LayerConfig(rates=THREE_RATES if three else EIGHT_RATES, hidden=args.hidden,
                      symbol_power=args.symbol_power, wire_repair=args.wire_repair, attribute_context=args.attribute_context,
                      repaired_prefix=args.repaired_prefix, separate_repairs=bool(args.separate_repairs_from),
                      spatial_prefix=bool(args.spatial_prefix_from), spatial_content=args.spatial_content,
                      message_mode=args.message_mode, spatial_variant=args.spatial_variant,
                      split_q1_prediction=bool(args.split_q1_prediction_from),
                      directional_protection=args.directional_protection,
                      joint_direction=args.joint_direction,
                      sensitive_subspace=args.sensitive_subspace,
                      block_directional_power=args.block_directional_power,
                      low_modulation=bool(args.low_modulation_from),
                      q2_sender_final_tiers=bool(args.q2_sender_layout_from),
                      cooperative_through=args.through_tier if args.cooperative_from else 0)
    last_tier = 1 if args.q1_content_gate or args.q1_shape_supervision else args.through_tier or cfg.layer_count
    phases = schedule(args, last_tier)
    plan = dict(version=cfg.family, channel=cfg.to_dict(), schedule=phases,
        total_updates=sum(phase['steps'] for phase in phases),
        semantic_slot=dict(checkpoint=args.semantic_checkpoint, accepted=['shared128', 'shared256', 'split128', 'split256', 'split_full_geometry128']),
        settings={k: v for k, v in vars(args).items()
                  if k not in ('resume', 'dry_run', 'out', 'device', 'xyz_compression', 'three_tier_scratch', 'three_tier_joint',
                               'grouped_attribute_supervision', 'equal_attribute_weights', 'grouped_latent_supervision',
                               'q1_content_gate', 'q1_shape_supervision', 'record_symbol_diagnostics',
                               'local_response_weight', 'symbol_power', 'wire_repair', 'repaired_prefix', 'through_tier',
                               'bootstrap_finite_steps', 'render_finite_steps', 'attribute_context', 'train_scenes',
                               'stable_context_render', 'q2_sender_layout_from', 'cooperative_from', 'repaired_prefix_from',
                               'separate_repairs_from', 'spatial_prefix_from', 'spatial_content',
                               'message_mode', 'spatial_variant', 'memory_fraction', 'noise_render_feedback',
                               'wire_recalibrate_from', 'low_modulation_from', 'surface_consistency',
                               'render_contrast', 'contrast_reference', 'directional_protection', 'block_directional_power',
                               'q1_render_groups', 'spatial_render_groups', 'spatial_eval_groups',
                               'dynamic_direction_from', 'sensitive_subspace', 'direction_head_only',
                               'joint_direction', 'profile_joint', 'joint_profile', 'stop_after_tier',
                               'pause_after_q1_bootstrap', 'channel_prefix_feedback', 'split_q1_prediction_from',
                               'nested_from', 'layout_archive', 'nested_reference')},
        initialization='fresh channel weights; frozen completed semantic checkpoint',
        objective='source RGB MSE + ssim_weight*(1-SSIM) + latent_weight*latent_MSE + attribute_weight*attribute_loss',
        bootstrap_objective='latent_weight*latent_MSE + attribute_weight*attribute_loss',
        power='binary16 block/layer RMS over actual layer donors; fixed delivery plan; paired full-slot AWGN',
        selection='fixed final; validation reports only; tests never select weights',
        cost_protocol='digital_side_file_v1; actual LDPC4096/6144 + 16QAM; no ARQ',
        cache='frozen semantic latents in CPU RAM, rebuilt on resume; never cache noisy receiver outputs')
    if args.train_scenes:
        plan['settings']['train_scenes'] = args.train_scenes
    if args.message_mode == tier_messages.MODE:
        plan['attribute_messages'] = dict(
            width=tier_messages.WIDTH, heads=tier_messages.HEADS, key_dim=tier_messages.KEY,
            value_dim=tier_messages.VALUE, gate='one per attribute, band and head',
            sides=['sender', 'receiver'], affinity='shared prefix capped at each band',
            values='base, second minus base, third minus second. Independent donor sets and softmax.',
            sender='source y for q1, simulated prefixes through previous tier for q2/q3',
            receiver='all arrived bands. Replace external correction on arrival, retain otherwise.',
            initial='zero output per band', wire_probe='current weighted wire / main auxiliary gradient norms on repair parameters, bootstrap only')
    elif args.message_mode != 'scalar12':
        plan['attribute_messages'] = dict(
            width=MESSAGE_WIDTHS[args.message_mode], attention='channel' if args.message_mode == 'vector12' else 'scalar',
            sides=['sender', 'receiver'], gate='one per group', affinity='common prefix',
            initial='zero message output, zero channel score offsets')
    if args.spatial_content:
        from .spatial_content import MESSAGE_DIM
        plan['spatial_content'] = dict(
            before_residual_blocks=[2, 3], message_dim=MESSAGE_DIM, initial='zero residuals',
            inputs='own hidden, neighboring content contrast and SNR at both ends',
            active='same-segment hidden or earlier decoded prefix, excluding q0 and self',
            state=('original progressive recursion, separate outer base and enhancement messages'
                   if args.message_mode == tier_messages.MODE else
                   'original progressive recursion, outer attribute messages unchanged'))
        if args.spatial_variant == 'noise':
            plan['spatial_content']['receiver_noise'] = (
                'per-real sigma and log1p(sigma * received prefix scales), zero on clean and sender proxy')
        if args.spatial_variant == 'split':
            plan['spatial_content']['fusion'] = (
                'own and neighbor contrast branches at both ends, isolated active points retain own branch')
        if args.spatial_variant == 'own_skip':
            plan['spatial_content']['shortcut'] = (
                'first q1 decoder exchange only, zero neighbor contrast on the skip, full residual branch')
        if args.spatial_variant == 'surface':
            plan['spatial_content']['surface'] = dict(
                bias=[7, 32, 16, 1], initial='zero final projection', sides=['sender', 'receiver'],
                fit='two-pass weighted PCA on delivered coordinates, confidence product, unchanged candidates')
        if args.surface_consistency:
            plan['surface_consistency'] = surface_protocol()
    if args.noise_render_feedback:
        from .noise_render_feedback import protocol
        count = len(args.train_scenes)
        visits = context_visits(args.render_steps//count, args.render_finite_steps//count)
        plan['noise_render_feedback'] = protocol(visits, count)
    if args.render_contrast:
        from .render_contrast import protocol
        plan['render_contrast'] = protocol(args.render_contrast, args.contrast_reference)
    if args.spatial_prefix_from or args.wire_recalibrate_from or args.low_modulation_from:
        inherited = sum(p['steps'] for p in phases[:2])
        start = args.spatial_prefix_from or args.wire_recalibrate_from or args.low_modulation_from
        plan['initialization'] = dict(q1_checkpoint=str(Path(start).resolve()),
                                      inherited_steps=inherited, remaining_steps=plan['total_updates']-inherited,
                                      first_train_tier=2, new_parameters=[])
    if args.low_modulation_from:
        plan['initialization']['new_parameters'] = ['attribute_context.{1,2}.receiver.groups.*.low_modulation']
        plan['low_modulation'] = dict(
            scope='only lower-tier donors to a point receiving its current enhancement',
            context='independent masked attention for low donors and the original same-tier messages',
            update='bias-free output of modulated local enhancement, zero output at initialization')
    if args.spatial_prefix_from:
        plan['spatial_prefix'] = dict(
            state='completed latent after one synchronous spatial increment per visible arrival',
            sender='simulate the same recurrence using the transmitted prefix without channel noise',
            receiver='next decoder consumes the completed previous state and repaired I/Q prefix',
            before='current core includes all preceding spatial increments')
    if args.repaired_prefix_from or args.separate_repairs_from:
        inherited = sum(p['steps'] for p in phases[:2])
        previous = args.repaired_prefix_from or args.separate_repairs_from
        initial = ('independent copies of the raw enhancement input columns for point and neighbor corrections'
                   if args.separate_repairs_from else 'zero-initialized prefix corrections')
        plan['initialization'] = dict(q1_checkpoint=str(Path(previous).resolve()),
                                      inherited_steps=inherited, remaining_steps=plan['total_updates']-inherited,
                                      first_train_tier=2, new_parameters=initial)
    if args.q2_sender_layout_from:
        plan['initialization'] = dict(q1_checkpoint=str(Path(args.q2_sender_layout_from).resolve()),
                                      inherited_steps=sum(p['steps'] for p in phases[:2]),
                                      sender='q2 relative planned tier on each live edge; values from the q1 prefix')
    if args.cooperative_from:
        plan['initialization'] = dict(checkpoint=str(Path(args.cooperative_from).resolve()),
                                      inherited_steps=sum(p['steps'] for p in phases[:-2]),
                                      train_tier=last_tier)
        plan['cooperation'] = dict(sender='directed prefix residuals before shared power normalization',
                                   receiver='retain lower prefix plus messages from received increments, pair and agreement',
                                   route=False, first_layer=2, last_layer=last_tier)
    if args.attribute_context:
        plan['attribute_context'] = dict(groups=['geometry_opacity_40', 'dc_16', 'sh_72'],
            layouts='per scene and condition, add one mixed/retention update per four uniform updates',
            candidates='16 nearest in original Morton block including self; exclude self and q0 from donor edges',
            keep='recompute frozen source and clean response on the current retained set',
            decoder='common-prefix affinity, own base plus gated messages, synchronous at every prefix arrival',
            paired='one selected donor per recipient; higher donor capped to recipient tier, lower donor off / q1 carried / full',
            readout='identical packet and wire repair in all attribute interventions; hold nonrecipient rendered attributes fixed',
            strata='source DC and log-shape differences: both below median, or each above its upper quartile; evaluation only',
            supervision='retained-point losses and source render, current channel increment and its spatial modules')
    if args.wire_repair:
        plan['wire_repair'] = dict(gradient_ratio=.1, calibration='two bootstrap batches per training scene per tier',
            train='current transmitter, channel decoder, pointwise and neighborhood symbol recovery',
            auxiliary='current normalized transmitted increment, detached target and receiver inputs',
            donor_censor=.2, query_dropout=.1, finite='identity', snr_db=args.snr)
        if args.repaired_prefix:
            plan['wire_repair']['prefix_input'] = 'raw I/Q and signed previous repairs on own and visible donor slots'
        if args.separate_repairs_from:
            plan['wire_repair']['decoder_input'] = ('unchanged repaired q1, raw visible enhancements and '
                'independently projected point and neighbor corrections at the received block scales')
        for key in ('objective', 'bootstrap_objective'):
            plan[key] += ' + AWGN-only calibrated symbol reconstruction MSE'
    if args.through_tier is not None:
        plan['trained_rates'] = list(cfg.rates[:last_tier+1])
    if args.stable_context_render:
        plan['render_stability'] = dict(covariance_gradient='per_pixel_outer_product_v1',
                                        bin_budget_bytes=1 << 30, render_parameter_grad_limit=24.)
    if args.bootstrap_finite_steps or args.render_finite_steps:
        plan['finite_noiseless_rotation'] = 'interleave evenly per training scene; explicit AWGN budget retained'
    if args.symbol_power != 'none':
        plan['power'] = ('per-symbol gains before binary16 block/segment normalization; '
                         'AWGN fixed at nominal unit complex power')
        plan['symbol_power_training'] = dict(
            receive=args.symbol_power, initial_filter_strength=1/(1+math.exp(3)) if args.symbol_power == 'matched' else 0.,
            prior='training-only EMA of pre-gain first and second moments, rate 0.01'
                  if args.symbol_power == 'matched' else None,
            prefix='process each increment with its own receiver; freeze earlier increments',
            settings='same source, optimizer, cameras, noise and seed in both arms')
    if args.record_symbol_diagnostics:
        plan['record_symbol_diagnostics'] = True
    if args.local_response_weight:
        plan['local_response'] = dict(weight=args.local_response_weight, phases=['bootstrap', 'render'],
            target='frozen semantic decoder at clean y, same delivered XYZ and active block mask',
            directions='4 sampled training camera centers + 4 uniform sphere directions per step',
            reduction='legacy isolated Gaussian response MSE over probes and equally weighted black/white backgrounds',
            gradient_probe='weighted response and baseline auxiliary L2 norms at recovered latent; first batch on scene visits 1, 125, 250, ... per phase')
        for key in ('bootstrap_objective', 'objective'):
            plan[key] += ' + local_response_weight*local_response_loss'
    if args.joint_direction:
        from .joint_direction import protocol
        from .directional_supervision import WIRE_TARGET
        plan['joint_direction'] = protocol()
        plan['wire_repair']['auxiliary'] = WIRE_TARGET
        plan['power'] += ' + fixed relative gains and per-block increment energy conservation'
        for key in ('objective', 'bootstrap_objective'):
            plan[key] += ' + online calibrated efficiency, inverse damage and alignment for protection only'
    if args.directional_protection:
        from .directional_supervision import OBJECTIVE, WIRE_TARGET, protocol
        count = len(args.train_scenes)
        visits = context_visits(args.render_steps//count, args.render_finite_steps//count)
        if args.sensitive_subspace:
            from . import subspace_training
            plan['directional_protection'] = subspace_training.protocol(
                phases, count, head_only=args.direction_head_only)
            plan['bootstrap_objective'] += subspace_training.OBJECTIVE
            plan['objective'] += subspace_training.OBJECTIVE
        else:
            plan['directional_protection'] = protocol(visits, count, block_power=args.block_directional_power,
                                                      dynamic=bool(args.dynamic_direction_from))
            plan['objective'] += OBJECTIVE
        if args.dynamic_direction_from:
            plan['initialization'] = dict(direction_bootstrap=str(Path(args.dynamic_direction_from).resolve()),
                                          parent=plan['initialization'])
        if args.q1_render_groups > 1:
            plan['q1_render_groups'] = args.q1_render_groups
        plan['wire_repair']['auxiliary'] = WIRE_TARGET
    if three:
        plan['semantic_slot']['accepted'] = [PRIVATE_ONLY]
        plan['bootstrap_validation_steps'] = sorted(
            {v + v*args.bootstrap_finite_steps//args.bootstrap_steps
             for v in (500, 2000, 4000, args.bootstrap_steps) if v <= args.bootstrap_steps})
        if args.wire_recalibrate_from:
            plan['wire_recalibration'] = dict(
                after_bootstrap_step=plan['bootstrap_validation_steps'][0],
                calibration='repeat initial train-only gradient calibration once per enhancement tier',
                scope='same pointwise and neighbor repair parameters, latent + attributes + local response',
                target_ratio=plan['wire_repair']['gradient_ratio'], render='hold recalibrated weight fixed')
        plan['budget_reference'] = 'old 8/24/48 main had 8000 noisy minibatch updates for each prefix'
        plan['prefix_training'] = 'freeze the semantic model and all channel layers except the current increment'
    if args.grouped_attribute_supervision:
        weights = EQUAL_WEIGHTS if args.equal_attribute_weights else WEIGHTS
        latent_weight, attribute_weight = (
            (args.latent_weight, args.attribute_weight) if args.grouped_latent_supervision else (0., 1.))
        plan['settings'].update(latent_weight=latent_weight, attribute_weight=attribute_weight)
        plan['objective'] = 'source RGB MSE + ssim_weight*(1-SSIM) + the same tier-weighted normalized attribute loss as bootstrap'
        plan['bootstrap_objective'] = 'weighted normalized shape, opacity, base RGB and high-order directional RGB MSE'
        plan['attribute_supervision'] = dict(mode='grouped_attributes_v2', latent_weight=latent_weight,
            target='source PLY', attribute_weight=dict.fromkeys(('bootstrap', 'render', 'neighbor'), attribute_weight),
            weights_by_complex_symbols={str(cfg.rates[tier]): row for tier, row in weights.items()},
            scales='fixed train-scene attribute variance; spherical SH energy for high-order RGB',
            directions='rotating training camera directions; SH degrees 1..3 only')
        if args.equal_attribute_weights:
            plan['attribute_supervision']['mode'] = 'grouped_attributes_equal_v2'
            plan['bootstrap_objective'] = 'mean of normalized shape, opacity, base RGB and high-order directional RGB MSE'
            plan['objective'] = 'source RGB MSE + ssim_weight*(1-SSIM) + the same equal-weight attribute loss as bootstrap'
        if args.grouped_latent_supervision:
            plan['attribute_supervision']['mode'] = 'grouped_attributes_latent_v2'
            plan['bootstrap_objective'] = 'latent_weight*latent_MSE + attribute_weight*grouped_attribute_loss'
            plan['objective'] = 'source RGB MSE + ssim_weight*(1-SSIM) + ' + plan['bootstrap_objective']
    if args.q1_content_gate:
        plan['q1_content_gate'] = dict(location='q1 transmitter input', initial_multiplier=1.,
                                      symbols_per_gaussian=cfg.rates[1])
    if args.q1_shape_supervision:
        plan['q1_shape_supervision'] = dict(tier=1, symbols_per_gaussian=cfg.rates[1],
            teacher='frozen clean semantic decode with delivered XYZ; same clean opacity, DC and SH on both sides',
            bootstrap='normalized squared Gaussian footprint integral; teacher visible mass in four rotating training views',
            render='shape-only full-scene RGB MSE on the same training views as the baseline',
            channel='same 10 dB AWGN draw as the ordinary receiver path' if args.snr == 10 else 'same AWGN draw as baseline',
            coefficient='fixed per phase, 0.20 times median training-only original/unit shape gradient norm ratio',
            gradient_ratio=.20, calibration='two minibatches per training scene for bootstrap; four training poses per scene for render')
        plan['bootstrap_objective'] += ' + fixed_coverage_weight*visible_footprint_distortion'
        plan['objective'] += ' + fixed_shape_render_weight*shape_only_render_MSE'
    if args.three_tier_joint:
        plan['training_mode'] = 'joint_prefix_mean'
        plan['prefix_training'] = 'freeze the semantic model; average the three prefix gradients before each channel update'
        plan['supervision_per_tier'] = dict(bootstrap=args.bootstrap_steps, render=args.render_steps)
        plan['trainable_prefixes'] = list(cfg.rates[1:])
    if args.channel_prefix_feedback:
        from .channel_prefix_training import describe
        describe(plan)
        if args.split_q1_prediction_from:
            path = Path(args.split_q1_prediction_from).resolve()
            if path.name != 'initial_03.pt':
                raise ValueError('需要第一轮结束的 initial_03.pt 及同目录前两档存档')
            plan['initialization'] = dict(split_q1_prediction_from=str(path),
                predictor='copy q1 receiver, fresh Adam state, trained by q2/q3 feedback to q1',
                parent=plan['initialization'])
        if args.nested_from:
            path = Path(args.nested_from).resolve()
            if path.name != 'initial_03.pt':
                raise ValueError('需要三档中点 initial_03.pt')
            plan['initialization'] = dict(nested_from=str(path), parent=plan['initialization'])
    if args.dry_run and not args.semantic_checkpoint:
        if not three:
            from .semantic_attribute_codec import SPLIT128_LAYOUTS
            plan['semantic_slot']['accepted'].extend(SPLIT128_LAYOUTS)
        return None, None, json.loads(json.dumps(plan))
    if not args.semantic_checkpoint:
        raise ValueError('set --semantic-checkpoint after the semantic experiment finishes')
    source = Path(args.semantic_checkpoint).resolve()
    out = Path(args.out).resolve()
    if out.is_relative_to(source.parent) or source.is_relative_to(out):
        raise ValueError('channel output must be separate from the semantic checkpoint')
    semantic, saved = load_semantic_slot(source)
    old_plan = out/'plan.json'
    fork = (args.q2_sender_layout_from or args.cooperative_from or args.repaired_prefix_from
            or args.separate_repairs_from or args.spatial_prefix_from or args.wire_recalibrate_from
            or args.low_modulation_from or args.dynamic_direction_from or args.split_q1_prediction_from or args.nested_from)
    source_plan = Path(fork).resolve().parent.parent/'plan.json' if fork else None
    if (args.resume and old_plan.is_file()) or source_plan is not None:
        inherited_plan = old_plan if args.resume else source_plan
        wire_cfg = json.loads(inherited_plan.read_text(encoding='utf8'))['semantic_slot']['config']
        semantic.cfg.position_compression = wire_cfg.get('position_compression', 'delta_zlib')
        semantic.cfg.position_compression_level = wire_cfg.get('position_compression_level', 6)
        if args.xyz_compression and args.xyz_compression != semantic.cfg.position_compression:
            raise ValueError('继承的 XYZ16 无损封装与指定格式不符')
    else:
        semantic.cfg.position_compression = args.xyz_compression or MORTON_XYZ
        semantic.cfg.position_compression_level = 3 if semantic.cfg.position_compression == MORTON_XYZ else 6
    if three and semantic.arm != PRIVATE_ONLY:
        raise ValueError(f'three-tier training requires {PRIVATE_ONLY}/checkpoints/final.pt')
    if semantic.arm not in plan['semantic_slot']['accepted']:
        plan['semantic_slot']['accepted'].append(semantic.arm)
    plan['semantic_slot'].update(arm=semantic.arm, latent_dim=semantic.cfg.latent_dim,
        config=semantic.cfg.to_dict(), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        state_sha256=state_digest(semantic.state_dict()))
    specs = saved['plan']['selected_scenes']+[saved['plan']['heldout_scene']]
    if args.train_scenes:
        lookup = {s['name']: s for s in saved['plan']['selected_scenes'] if s['role'] == 'train'}
        if any(name not in lookup for name in args.train_scenes):
            raise ValueError('a requested scene was not in the semantic training split')
        specs = [lookup[name] for name in args.train_scenes] + [saved['plan']['heldout_scene']]
    if args.manifest:
        locations = {s['name']: s for s in manifest(args.manifest)}
        specs = [dict(s, **{k: locations[s['name']][k] for k in ('ply', 'source')}) for s in specs]
    train = [s for s in specs if s['role'] == 'train']
    if not train or any(row['steps'] % len(train) or row.get('finite_noiseless_steps', 0) % len(train)
                        for row in plan['schedule']):
        raise ValueError('each phase and condition budget must be divisible by the training scene count')
    for spec in specs:
        record = saved['scene_records'][spec['name']]
        if spec['role'] == 'train' and len(record['train_view_names']) < args.views_per_step:
            raise ValueError('insufficient source training views')
        names = record['train_view_names']+record['validation_view_names']+record['test_view_names']
        if len(names) != len(set(names)):
            raise ValueError('source camera splits overlap')
        for key in ('ply', 'source'):
            if not Path(spec[key]).exists():
                raise FileNotFoundError(spec[key])
    plan['selected_scenes'] = specs
    if args.nested_from:
        from .nested_layouts import describe
        plan['nested_layouts'] = describe(args.layout_archive, specs)
        if args.nested_reference:
            path = Path(args.nested_reference).resolve()
            with path.open('rb') as f:
                plan['nested_layouts']['reference'] = dict(path=str(path), sha256=hashlib.file_digest(f, 'sha256').hexdigest())
        plan['channel_prefix_feedback']['render'] = 'pass 2 mixed: retained source at all tiers, nested feedback'
    plan['scene_records'] = saved['scene_records']
    plan['camera_policy'] = 'inherit semantic train/validation/test identities exactly; train rotates independently per phase'
    return semantic, saved, json.loads(json.dumps(plan))


@torch.no_grad()
def cache_scene(model, scene, *, local_response=False, response_teacher=None):
    device = next(model.parameters()).device
    model.eval(); model.set_scene_geometry(scene.geometry)
    if response_teacher is not None:
        response_teacher.set_scene_geometry(scene.geometry)
    response_decoder = model.semantic if response_teacher is None else response_teacher
    batches, blocks, training_batches = [], [], []
    for f, ids in zip(scene.groups, scene.group_ids):
        f, active = f.to(device), (ids >= 0).to(device)
        y = model.semantic.encode(f, active)
        parts = [f, y]
        if local_response:
            side = delivered_positions(f[..., :3], active.long(), model.cfg)
            parts.append(response_decoder.decode(y, active, side))
        data = torch.cat(parts, -1).cpu()
        training_batches.append(data)
        # The evaluator and packet exporter consume exactly features + clean latent.
        batches.append(data[..., :f.shape[-1]+y.shape[-1]] if local_response else data)
        blocks.extend(data[i, :int(valid.sum())] for i, valid in enumerate(ids >= 0))
    return dict(batches=batches, blocks=blocks, training_batches=training_batches)


def sample_blocks(blocks, count, visit, seed, *, with_indices=False, resident=None):
    selected, previous_epoch, permutation = [], None, None
    for position in range((visit-1)*count, visit*count):
        epoch, offset = divmod(position, len(blocks))
        if epoch != previous_epoch:
            permutation = torch.randperm(len(blocks), generator=torch.Generator().manual_seed(seed+epoch*100003))
            previous_epoch = epoch
        selected.append(int(permutation[offset]))
    items = [blocks[i] for i in selected]
    if resident is not None:
        data = resident.index_select(0, torch.tensor(selected, device=resident.device))[:, :max(map(len, items))]
    else:
        data = pad_sequence(items, batch_first=True)
    active = torch.arange(data.shape[1])[None] < torch.tensor([len(b) for b in items])[:, None]
    return (data, active, selected) if with_indices else (data, active)


def clean_response_loss(model, scene, pred, target, centers, seed, responses=None):
    views, _ = color_directions(target[:, :3], scene.geometry, centers, 8, seed)
    response, _ = local_response_loss(pred, target, scene.geometry, model, directions=views, responses=responses)
    return response


def batch_objective(model, scene, data, q, cameras, scales, args, *, grouped_tier=None,
                    response_centers=None, response_seed=None, gradient_probe=None, shape_coverage=None,
                    noiseless=False, reconstruction=None, surface_batch=None, render_chunks=None,
                    joint_update=None):
    from .semantic_attribute_codec import attribute_objective
    latent_end = 59 + model.cfg.latent_dim
    f, y, active = data[..., :59], data[..., 59:latent_end], q > 0
    surface = getattr(args, 'surface_consistency', False)
    if reconstruction is None:
        options = {}
        if surface or surface_batch is not None:
            options['surface_batch'] = {} if surface_batch is None else surface_batch
        reconstruction = model.forward_cached(f, y, q, args.snr, noiseless=noiseless, **options)
    pred, yh, wire = reconstruction
    directions = directions_for(scene, f, active, cameras)
    if grouped_tier is not None:
        raw = to_raw(pred[active], scene.geometry, model)
        target = to_raw(f[active], scene.geometry, model)
        tier = q[active] if grouped_tier == 'mixed' else grouped_tier
        attrs, terms = grouped_objective(raw, target, directions, scales, tier,
                                        equal_weights=getattr(args, 'equal_attribute_weights', False))
        supervise_latent = getattr(args, 'grouped_latent_supervision', False)
        recovered = yh if supervise_latent else yh.detach()
        latent = (recovered[active]-y[active]).square().mean()
        auxiliary = args.latent_weight*latent+args.attribute_weight*attrs if supervise_latent else attrs
        return raw, auxiliary, dict(terms, attributes=attrs, latent=latent,
                                    transmitted_power=wire['transmitted_power'])
    latent = (yh[active]-y[active]).square().mean()
    attrs, terms = attribute_objective(pred[active], f[active], scene.geometry, model, directions, scales)
    auxiliary = args.latent_weight*latent+args.attribute_weight*attrs
    terms = dict(terms, latent=latent, attributes=attrs, transmitted_power=wire['transmitted_power'])
    if getattr(args, 'block_directional_power', False) and gradient_probe is not None and (
            'block_transfer_fraction' not in gradient_probe and torch.is_grad_enabled()):
        from .directional_protection import block_transfer
        lo, hi = model.prefix_widths[model.active_stage-1:model.active_stage+1]
        total, moved, error = block_transfer(wire['canonical'][..., lo:hi], wire['transmitted'][..., lo:hi])
        gradient_probe.update(block_transfer_fraction=float(moved.sum()/total.sum().clamp_min(1.e-30)),
                              block_energy_peak_relative_error=float(error.max()))
    if getattr(args, 'local_response_weight', 0.):
        target = data[..., latent_end:][active]
        responses = [] if joint_update is not None else None
        response = clean_response_loss(model, scene, pred[active], target, response_centers, response_seed, responses)
        if joint_update is not None:
            joint_update.observe(None, wire, attributes=pred[active][:, 3:], responses=responses)
        weighted = args.local_response_weight*response
        if gradient_probe is not None and 'baseline_latent_grad_norm' not in gradient_probe and torch.is_grad_enabled():
            for key, objective in [('baseline', auxiliary), ('response', weighted)]:
                grad, = torch.autograd.grad(objective, yh, retain_graph=True)
                gradient_probe[key+'_latent_grad_norm'] = float(grad.detach().norm())
        auxiliary = auxiliary + weighted
        terms['local_response'] = response
    if 'wire_loss' in wire:
        terms['wire_mse'] = wire['wire_loss']
        if (gradient_probe is not None and gradient_probe.get('measure_wire_ratio')
                and torch.is_grad_enabled()):
            # 与起始校准使用同一组参数和同一口径。仅观测，不改变权重和优化器梯度。
            parameters = tuple(model.wire_repair.layers[model.active_stage-1].parameters())
            norms = []
            for item in (auxiliary, wire['wire_loss']):
                grads = torch.autograd.grad(item, parameters, retain_graph=True)
                norms.append(torch.stack([g.detach().norm() for g in grads]).norm())
            main, weighted = float(norms[0]), float(norms[1])*model.wire_weight
            gradient_probe.update(wire_main_grad_norm=main, weighted_wire_grad_norm=weighted,
                                  wire_to_main_grad_ratio=weighted/main if main else None)
        auxiliary = auxiliary + getattr(model, 'wire_weight', 0.)*wire['wire_loss']
    raw = to_raw(pred[active], scene.geometry, model)
    if surface:
        from .surface_geometry import surface_errors
        target = to_raw(f[active].detach(), scene.geometry, model)
        coverage, thickness, mass = surface_errors(raw, target, wire['surface_graph'], active,
                                                   wire['surface_xyz'], chunks=render_chunks)
        unit = coverage + thickness
        weight = model.surface_weight
        if (gradient_probe is not None and 'surface_unit_norm' not in gradient_probe
                and torch.is_grad_enabled()):
            main, = torch.autograd.grad(auxiliary, yh, retain_graph=True)
            extra, = torch.autograd.grad(unit, yh, retain_graph=True)
            m, e = float(main.norm()), float(extra.norm())
            gradient_probe.update(surface_main_norm=m, surface_unit_norm=e,
                                  surface_gradient_ratio=weight*e/m if m else None,
                                  surface_cosine=float((main*extra).sum())/(m*e) if m*e else None)
        if weight:
            auxiliary = auxiliary + weight*unit
        terms.update(surface_coverage=coverage, surface_thickness=thickness, surface_weighted=weight*unit)
    if shape_coverage is not None:
        teacher, blocks, weight = shape_coverage
        coverage = teacher.coverage(raw, blocks, cameras)
        if gradient_probe is not None and torch.is_grad_enabled():
            for name, value in [('original_aux', auxiliary), ('unit_coverage', coverage)]:
                gradient, = torch.autograd.grad(value, yh, retain_graph=True)
                gradient_probe[name+'_latent_grad_norm'] = float(gradient.detach().norm())
        auxiliary = auxiliary + weight * coverage
        terms['visible_footprint'] = coverage
    return raw, auxiliary, terms


class RenderWireProbe:
    """在渲染反传重放时累计整场梯度。按有效点数加权后才计算范数。"""

    def __init__(self, model, tier):
        self.parameters = tuple(model.wire_repair.layers[tier-1].parameters())
        self.weight = model.wire_weight
        self.total = {}

    def observe(self, raw, auxiliary, terms):
        if not torch.is_grad_enabled():
            return
        for key, loss in (('aux', auxiliary), ('wire', terms['wire_mse'])):
            parts = torch.autograd.grad(loss, self.parameters, retain_graph=True)
            grad = torch.cat([g.detach().flatten() for g in parts])
            self.total[key] = self.total.get(key, 0.) + len(raw)*grad

    def metrics(self, count):
        full = torch.cat([p.grad.detach().flatten() for p in self.parameters])
        aux = self.total['aux']/count
        wire = self.total['wire']*(self.weight/count)
        render = full-aux
        w, main, image = (float(g.norm()) for g in (wire, aux-wire, render))
        return dict(wire_main_grad_norm=main, weighted_wire_grad_norm=w,
                    wire_to_main_grad_ratio=w/main if main else None,
                    wire_to_render_grad_ratio=w/image if image else None,
                    wire_render_cosine=float(torch.dot(wire, render))/(w*image) if w and image else None)


def group_render_batches(batches, layouts, groups):
    """只拼接完整的块。记录各原批次的块数，保留最后一个短批及原始噪声顺序。"""
    data, tiers, chunks = zip(*spatial_batches(batches, layouts, groups))
    return list(data), list(tiers), list(chunks)


group_q1_render = group_render_batches


def train_update(model, scene, cache, phase, visit, cameras, scales, args, index, *, global_step=None,
                 shape_weight=None, noiseless=False, mixed=False, feedback=False, contrast=None,
                 direction_calibration=None):
    if contrast is not None:
        from .render_contrast import update as add_contrast
        contrast_seed = 2**32 + args.seed + 1000003*global_step
        if noiseless or (phase['phase'] == 'bootstrap' and args.render_contrast not in ('tx', 'tx_multi')):
            raise ValueError('当前更新不接受渲染对比监督')
    if feedback and (noiseless or phase['phase'] != 'render' or not args.noise_render_feedback):
        raise ValueError('局部噪声反馈只能用于指定的带噪渲染更新')
    device = next(model.parameters()).device
    model.train(); model.set_scene_geometry(scene.geometry)
    layer = phase['stage']
    layout = 'mixed' if phase['phase'] == 'neighbor' else layer
    grouped_tier = layout if args.grouped_attribute_supervision else None
    options = dict(grouped_tier=grouped_tier, noiseless=noiseless)
    probe = {}
    online = getattr(args, 'joint_direction', False) and not noiseless
    if online:
        from .joint_direction_training import JointDirectionUpdate
        direction_seed = 2**33 + args.seed + 1000003*global_step
    recalibrate = bool(getattr(args, 'wire_recalibrate_from', None)) and layer > 1
    measure = not noiseless and visit % 125 in (1, 5)
    if recalibrate:
        probe['wire_weight'] = model.wire_weight if not noiseless else 0.
    if getattr(args, 'local_response_weight', 0.):
        centers = torch.stack([c.camera_center for c in scene.cameras]).to(device)
        options.update(response_centers=centers, response_seed=args.seed+900001*global_step,
                       gradient_probe=probe if visit == 1 or visit % 125 == 0 else None)
    if phase['phase'] == 'bootstrap':
        if online:
            update = JointDirectionUpdate(model, layer, args.snr, direction_seed)
            options['joint_update'] = update
        if (args.message_mode == tier_messages.MODE or recalibrate) and measure:
            probe['measure_wire_ratio'] = True
            options['gradient_probe'] = probe
        directional = direction_calibration is not None and getattr(args, 'sensitive_subspace', False)
        sample = sample_blocks(cache['blocks'], scene.record['blocks_per_batch'], visit,
                               args.seed+index*1009+layer*100003,
                               resident=cache.get('resident') if not mixed and getattr(args, 'gpu_samples', True) else None,
                               with_indices=shape_weight is not None or contrast is not None or directional)
        data, active = sample[:2]
        if shape_weight is not None:
            options['shape_coverage'] = (cache['shape_teacher'], sample[2], shape_weight)
        q = active.long()*layer
        if mixed:
            generator = torch.Generator().manual_seed(args.seed + 1009*visit + 100003*layer + index)
            q = sample_layout(data, active, layer, scene.geometry.span, generator)
            if online or getattr(args, 'channel_prefix_feedback', False):
                data = data.to(device)
            data = masked_batch(model, data, q, local_response=bool(args.local_response_weight))
            probe['tier_counts'] = torch.bincount(q[active], minlength=4).tolist()
        if directional:
            from .subspace_training import SubspaceUpdate
            if noiseless:
                raise ValueError('方向监督仅用于带噪更新')
            seed = 2**33 + args.seed + 1000003*global_step
            target = cache['attribute_probes'].sample(sample[2], q > 0, seed)
            update = SubspaceUpdate(model, args.snr, seed, sample=target, head_only=args.direction_head_only)
            data, q = data.to(device), q.to(device)
            obs = model.forward_cached(data[..., :59], data[..., 59:59+model.cfg.latent_dim], q, args.snr)
            options['reconstruction'] = obs
        raw, loss, terms = batch_objective(model, scene, data.to(device), q.to(device), cameras, scales, args,
                                          **options)
        if directional:
            update.observe(raw, q, obs[2])
        loss.backward()
        if directional or online:
            probe['directional'] = update.finish()
        if contrast is not None:
            probe['render_contrast'] = add_contrast(model, contrast, scene, cameras, args.render_contrast,
                                                    contrast_seed, sample=(data, q, sample[2]))
        return loss.detach(), {**{k+'_loss': float(v.detach()) for k, v in terms.items()}, **probe}
    layout_seed = args.seed+visit*1009+index
    batches = cache.get('resident_batches', cache['training_batches'])
    if mixed:
        layouts = scene_layout(scene, layer, layout_seed)
        counts = sum(torch.bincount(q[ids >= 0], minlength=4) for q, ids in zip(layouts, scene.group_ids))
        probe['tier_counts'] = counts.tolist()
    else:
        layouts = layout_for(scene, layout, layout_seed, layers=model.layer_config.layer_count)
    contexts = None
    groups = max(getattr(args, 'q1_render_groups', 1), getattr(args, 'spatial_render_groups', 1))
    if groups > 1 or online:
        batches, layouts, contexts = group_render_batches(batches, layouts, groups)
    if mixed:
        batches = [masked_batch(model, data, q, local_response=bool(args.local_response_weight))
                   for data, q in zip(batches, layouts)]
    objective = PerceptualImageObjective('mse_ssim', args.ssim_weight, device)
    task = PerceptualMultiViewRenderTask(cameras, scene.reference, scene.degree, scene.white_background, objective)
    if shape_weight is not None:
        task = ShapeRenderTask(task, cache['shape_teacher'], shape_weight)
    render_probe = RenderWireProbe(model, layer) if recalibrate and measure else None
    if direction_calibration is not None:
        from .directional_supervision import DirectionalUpdate
        if noiseless or not args.directional_protection:
            raise ValueError('方向监督需要保护网络和带噪渲染')
        seed = 2**33 + args.seed + 1000003*global_step
        if getattr(args, 'sensitive_subspace', False):
            from .subspace_training import SubspaceUpdate
            task = SubspaceUpdate(model, args.snr, seed, task=task, scene=scene, cameras=cameras,
                                  head_only=args.direction_head_only)
        else:
            task = DirectionalUpdate(task, model, layer, scene, cameras, args.snr, seed, direction_calibration)

    if online:
        task = JointDirectionUpdate(model, layer, args.snr, direction_seed, task=task, cameras=cameras, scene=scene)
    if direction_calibration is not None or groups > 1 or online:
        if getattr(args, 'surface_consistency', False):
            if mixed:
                planes = [{} for _ in batches]
            else:
                planes = cache.setdefault(('surface_planes', groups), [{} for _ in batches])
            contexts = list(zip(contexts, planes))

        def forward(data, q, context=None):
            chunks, surface_batch = context if getattr(args, 'surface_consistency', False) else (context, None)
            obs = model.forward_cached(data[..., :59], data[..., 59:59+model.cfg.latent_dim], q, args.snr,
                                       noiseless=noiseless, render_chunks=chunks, surface_batch=surface_batch)
            result = batch_objective(model, scene, data, q, cameras, scales, args, reconstruction=obs,
                                     render_chunks=chunks, **options)
            if direction_calibration is not None and torch.is_grad_enabled():
                task.observe(result[0], q, obs[2], q1_chunks=chunks)
            if online and torch.is_grad_enabled():
                task.observe(result[0], obs[2])
            return result
    elif feedback:
        from .noise_render_feedback import NoiseRenderTask, paired_batch
        task = NoiseRenderTask(task)
        contexts = range(len(batches))

        def forward(data, q, batch):
            def objective_for(observation):
                return batch_objective(model, scene, data, q, cameras, scales, args,
                                       reconstruction=observation, **options)
            seed = 2**31 + args.seed + global_step*1000003 + batch
            return paired_batch(model, data, q, scene, args.snr, seed, objective_for, task.finite_rows)
    elif getattr(args, 'surface_consistency', False) or getattr(args, 'spatial_variant', '') == 'surface':
        # 固定的满档布局按场景和批次复用平面。混档删点后重建，只在当次反传重放时复用。
        if mixed:
            contexts = [{} for _ in batches]
        else:
            if 'surface_planes' not in cache:
                cache['surface_planes'] = [{} for _ in batches]
            contexts = cache['surface_planes']

        def forward(data, q, batch):
            return batch_objective(model, scene, data, q, cameras, scales, args, surface_batch=batch, **options)
    else:
        def forward(data, q):
            result = batch_objective(model, scene, data, q, cameras, scales, args, **options)
            if render_probe is not None:
                render_probe.observe(*result)
            return result
    # Auxiliary already contains its explicit latent/attribute weights.
    if getattr(args, 'stable_context_render', False):
        from .stable_raster import window_splits
        start_splits = window_splits.get()
    loss, metrics = full_scene_step(model, list(zip(batches, layouts)), scene.geometry, args.snr,
        'none' if noiseless else 'awgn', task, attr_weight=1., mode='replay', profile=True,
        **render_geometry_batches(model.semantic, scene, forward, contexts, batch_count=len(batches)))
    if direction_calibration is not None or online:
        metrics['directional'] = task.finish()
        # 逐点方案的方向梯度与主损失分别记账。
        if 'weighted_loss' in metrics['directional']:
            loss = loss + metrics['directional']['weighted_loss']
    if contrast is not None:
        probe['render_contrast'] = add_contrast(model, contrast, scene, cameras, args.render_contrast,
                                                contrast_seed, layouts=layouts)
    if feedback:
        metrics.pop('scene_gradient_norms', None)  # 双场景拼接后不适用单场景的列切分。
        metrics['noise_render_feedback'] = task.metrics
    if render_probe is not None:
        probe.update(render_probe.metrics(metrics['retained_gaussians']))
    if getattr(args, 'stable_context_render', False):
        metrics['raster_window_splits'] = window_splits.get() - start_splits
    if shape_weight is not None:
        metrics.update(task.metrics)
    return loss, dict(metrics, **probe)


def calibrate_wire_weight(model, scenes, caches, tier, scales, args):
    device = next(model.parameters()).device
    parameters = tuple(model.wire_repair.layers[tier-1].parameters())
    records = []
    model.train()
    with preserved_rng(device):
        for i, scene in enumerate(scenes):
            model.set_scene_geometry(scene.geometry)
            cameras = [scene.cameras[k] for k in spaced_indices(len(scene.cameras), args.views_per_step)]
            centers = torch.stack([camera.camera_center for camera in scene.cameras]).to(device)
            for visit in (1, 2):
                data, active = sample_blocks(caches[scene.name]['blocks'], scene.record['blocks_per_batch'],
                                             visit, args.seed+i*1009+tier*100003)
                probe = {} if getattr(args, 'surface_consistency', False) else None
                _, main, terms = batch_objective(model, scene, data.to(device), active.to(device).long()*tier,
                    cameras, scales, args, response_centers=centers, response_seed=args.seed+visit,
                    gradient_probe=probe)
                norms = []
                for loss in (main, terms['wire_mse']):
                    grads = torch.autograd.grad(loss, parameters, retain_graph=True)
                    norms.append(float(torch.stack([g.detach().norm() for g in grads]).norm()))
                if not all(math.isfinite(v) and v > 0 for v in norms):
                    raise ValueError(f'invalid wire calibration on {scene.name}: {norms}')
                records.append(dict(scene=scene.name, visit=visit, main=norms[0], wire=norms[1]))
                if probe is not None:
                    records[-1].update(probe)
    result = dict(weight=.1*median(r['main']/r['wire'] for r in records), records=records)
    if getattr(args, 'surface_consistency', False):
        if not all(math.isfinite(r[k]) and r[k] > 0 for r in records
                   for k in ('surface_main_norm', 'surface_unit_norm')):
            raise ValueError('局部几何监督校准样本缺少有效的平面梯度')
        ratio = surface_protocol()['gradient_ratio']
        result['surface_weight'] = ratio*median(r['surface_main_norm']/r['surface_unit_norm'] for r in records)
    return result


def refresh_wire_weight(model, scenes, caches, tier, scales, args, progress):
    """同一批训练块、同一目标比例。排除旧码字项，保留两次测量供复核。"""
    cal = progress['wire_calibration']
    initial = cal[str(tier)]
    if tier not in (2, 3) or 'initial' in initial or model.wire_weight != initial['weight']:
        raise ValueError('码字重校准必须从本增强段的初始标定开始')
    model.wire_weight = 0.
    try:
        new = calibrate_wire_weight(model, scenes, caches, tier, scales, args)
    finally:
        model.wire_weight = initial['weight']
    if not math.isfinite(new['weight']) or new['weight'] <= 0:
        raise ValueError('重校准得到无效码字权重')
    model.wire_weight = new['weight']
    cal[str(tier)] = dict(new, initial=initial, after_bootstrap_step=progress['phase_step'])
    print(f"q{tier} wire recalibration after {progress['phase_step']} updates: "
          f"{initial['weight']:.8g} -> {model.wire_weight:.8g}", flush=True)


def calibrate_shape_weight(model, scenes, caches, phase, scales, args, ratio):
    """Choose one coefficient for both scenes using training data before the phase's first update."""
    device = next(model.parameters()).device
    records = []
    with preserved_rng(device):
        for index, scene in enumerate(scenes):
            cache = caches[scene.name]
            teacher = cache['shape_teacher']
            model.set_scene_geometry(scene.geometry)
            cameras = [scene.cameras[i] for i in spaced_indices(len(scene.cameras), args.views_per_step)]
            if phase == 'bootstrap':
                centers = torch.stack([c.camera_center for c in scene.cameras]).to(device)
                for visit in (1, 2):
                    data, mask, ids = sample_blocks(cache['blocks'], scene.record['blocks_per_batch'], visit,
                        args.seed+index*1009+100003, with_indices=True)
                    probe = {}
                    batch_objective(model, scene, data.to(device), mask.long().to(device), cameras, scales, args,
                        response_centers=centers, response_seed=args.seed+710001+visit, gradient_probe=probe,
                        shape_coverage=(teacher, ids, 1.))
                    records.append(dict(scene=scene.name, visit=visit, original=probe['original_aux_latent_grad_norm'],
                                        unit=probe['unit_coverage_latent_grad_norm']))
            else:
                cameras = [cameras[i] for i in spaced_indices(len(cameras), min(4, len(cameras)))]
                layouts = layout_for(scene, 1, args.seed)
                raw, _ = decode_cached(model, scene, cache['batches'], layouts, args.snr, args.seed+710001+index)
                objective = PerceptualImageObjective('mse_ssim', args.ssim_weight, device)
                base = PerceptualMultiViewRenderTask(cameras, scene.reference, scene.degree,
                                                     scene.white_background, objective)
                task = ShapeRenderTask(base, teacher, 1.)
                task.backward_scene(raw.to(device).detach().requires_grad_())
                records.append(dict(scene=scene.name, views=[str(c.image_name) for c in cameras],
                    original=task.metrics['original_render_shape_grad_norm'], unit=task.metrics['unit_render_shape_grad_norm']))
    if any(not math.isfinite(r[k]) or r[k] <= 0 for r in records for k in ('original', 'unit')):
        raise ValueError(f'empty or nonfinite training-only shape calibration: {records}')
    return dict(weight=ratio*median(r['original']/r['unit'] for r in records), target_gradient_ratio=ratio,
                records=records)


def save(path, model, optimizer, progress, plan, scales):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(dict(family=plan['version'], plan=plan, state=model.state_dict(),
        optimizer=optimizer.state_dict() if optimizer else None, progress=progress,
        rng=capture_rng(), loss_scales=scales), temporary)
    temporary.replace(path)


def _same_q1_inputs(parent, plan):
    # 迁移到另一台主机时允许文件路径及独立数字验收设备变化。语义权重哈希、
    # 点云和相机指纹、视角划分仍须匹配。make_scene 会从实际输入重新计算指纹。
    def inputs(source):
        slot = dict(source['semantic_slot'])
        slot.pop('checkpoint', None)
        settings = dict(source['settings'])
        for k in ('semantic_checkpoint', 'manifest', 'digital_python', 'digital_device'):
            settings.pop(k, None)
        specs = [{k: v for k, v in s.items() if k not in ('source', 'ply')}
                 for s in source['selected_scenes']]
        return slot, settings, specs, source['scene_records']
    return inputs(parent) == inputs(plan)


def fork_q1_prediction(model, out, plan):
    """从三档中点继续，保留原参数各自的 Adam 历史。"""
    from .channel_prefix_training import load_render_midpoint
    nested = 'nested_layouts' in plan
    directory = Path(plan['initialization']['nested_from' if nested else 'split_q1_prediction_from']).parent
    parent = json.loads((directory.parent/'plan.json').read_text(encoding='utf8'))
    channel = dict(plan['channel'])
    if not nested:
        del channel['split_q1_prediction']
    expected = dict(plan, channel=channel, initialization=plan['initialization']['parent'])
    if nested:
        del expected['nested_layouts']
        expected['channel_prefix_feedback'] = dict(plan['channel_prefix_feedback'],
            render='q1 sparse against retained source, q2/q3 mixed keep all points, original sparse evaluation')
    for key in ('semantic_slot', 'selected_scenes', 'settings'):
        expected[key] = parent[key]
    if parent != expected or not _same_q1_inputs(parent, plan):
        raise ValueError('继承三档中点需要相同的双分支 G2 权重、场景、训练设置和轮换')
    optimizers = {}
    for tier in (1, 2, 3):
        saved = load_render_midpoint(directory, parent, tier)
        optimizers[tier] = saved['optimizer']
    progress = saved['progress']
    start = progress['phase_index'] + 1
    if (start != 6 or progress['step'] != sum(r['steps'] for r in plan['schedule'][:start])
            or set(progress.get('wire_calibration', {})) != {'1', '2', '3'}):
        raise ValueError('三档第一轮存档的步数或码字标定不完整')
    if nested:
        model.load_state_dict(saved['state'], strict=True)
    else:
        model.load_shared_q1_state(saved['state'])
    # 续训跨过档位边界时也只依赖本次实验目录。
    path = out/'checkpoints'/'inherited_adam.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(plan=plan, optimizers=optimizers), path)
    saved['progress'] = dict(progress, phase_index=start, phase_step=0, frozen=None, evaluated=[])
    saved['optimizer'] = None
    return saved


def fork_q1(model, checkpoint, plan):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    parent, progress = saved['plan'], saved['progress']
    old_channel = dict(plan['channel'])
    separate = old_channel.pop('separate_repairs', False)
    spatial = old_channel.pop('spatial_prefix', False)
    low = old_channel.pop('low_modulation', False)
    recalibrate = 'wire_recalibration' in plan
    if (recalibrate or low) and (not old_channel.get('spatial_content') or 'wire_recalibration' in parent
                        or 'noise_render_feedback' in parent or parent.get('spatial_content') != plan['spatial_content']):
        raise ValueError('须从同结构且无噪声反馈的内部空间交互组 q1 继承')
    repaired = old_channel.get('repaired_prefix', False)
    if not separate and not spatial and not recalibrate and not low:
        del old_channel['repaired_prefix' if repaired else 'q2_sender_final_tiers']
    same_inputs = (_same_q1_inputs(parent, plan) if separate or spatial or recalibrate or low else
                   all(parent[k] == plan[k] for k in ('semantic_slot', 'selected_scenes', 'scene_records', 'settings')))
    q1, q2 = parent['schedule'][:2], plan['schedule'][:2]
    if (parent['channel'] != old_channel or q1 != q2 or saved['family'] != plan['version']
            or parent['schedule'][:4] != plan['schedule'][:4]
            or not same_inputs
            or (progress['phase_index'], progress['phase_step'], progress['step']) !=
               (1, q1[1]['steps'], sum(p['steps'] for p in q1))):
        raise ValueError('expected matched q1 end-of-render checkpoint, scene set and schedule')
    if repaired or separate or spatial or recalibrate or low:
        wire = dict(plan['wire_repair'])
        if repaired or separate:
            del wire['decoder_input' if separate else 'prefix_input']
        keys = ('local_response', 'render_stability', 'attribute_context', 'objective', 'bootstrap_objective')
        if (parent.get('wire_repair') != wire or any(parent.get(k) != plan.get(k) for k in keys)
                or set(progress.get('wire_calibration', {})) != {'1'}):
            raise ValueError('q1 的监督、邻域配置或码字校准与计划不符')
        if low:
            extra = {k: v for k, v in model.state_dict().items()
                     if k.startswith(('attribute_context.1.receiver.', 'attribute_context.2.receiver.'))
                     and '.low_modulation.' in k}
        elif spatial or recalibrate:
            extra = {}
        elif separate:
            # 复制父存档未训练的增强段投影，不依赖新进程构造模型时的随机数。
            extra = {f'decoders.{i}.repair_projection': model.initial_repair_weights(
                i+1, saved['state'][f'decoders.{i}.input.weight']) for i in (1, 2)}
        else:
            state = model.state_dict()
            names = [f'wire_repair.layers.{i}.{part}' for i in (1, 2)
                     for part in ('correction', 'context.correction')]
            extra = {key: torch.zeros_like(state[key]) for key in names}
    else:
        extra = {k: v for k, v in model.state_dict().items()
                 if k.startswith('attribute_context.1.sender.') and k.endswith('.tier_embedding')}
    if (not extra and not spatial and not recalibrate) or set(extra) & set(saved['state']):
        raise ValueError('expected an unconditioned historical q1 model')
    model.load_state_dict({**saved['state'], **extra}, strict=True)
    saved['optimizer'] = None
    saved['progress'] = dict(progress, phase_index=2, phase_step=0, frozen=None, evaluated=[])
    print(f'Forked verified q1 at step {progress["step"]}; starting q2 from the identical channel weights', flush=True)
    return saved


def fork_cooperation(model, checkpoint, plan):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    parent, progress = saved['plan'], saved['progress']
    level = model.layer_config.cooperative_through
    if level not in (2, 3):
        raise ValueError('需要已配置的协同增强层')
    old_channel = dict(plan['channel'])
    if level == 2:
        del old_channel['cooperative_through']
    else:
        old_channel['cooperative_through'] = 2
    first = 2*(level-1)
    previous = plan['schedule'][:first]
    expected = (first-1, previous[-1]['steps'], sum(v['steps'] for v in previous))
    keys = ('semantic_slot', 'selected_scenes', 'scene_records', 'settings', 'wire_repair',
            'local_response', 'render_stability', 'attribute_context')
    if (parent['channel'] != old_channel or saved['family'] != plan['version']
            or parent['schedule'][:first] != previous
            or any(parent.get(k) != plan.get(k) for k in keys)
            or (progress['phase_index'], progress['phase_step'], progress['step']) != expected):
        raise ValueError('协同训练需要同场景、同配置、上一档渲染结束的检查点')
    stem = f'attribute_context.{level-1}.cooperation.'
    extra = {k: v for k, v in model.state_dict().items() if k.startswith(stem)}
    if not extra or set(extra) & set(saved['state']):
        raise ValueError('新增协同层与上一档状态不匹配')
    model.load_state_dict({**saved['state'], **extra}, strict=True)
    saved['optimizer'] = None
    saved['progress'] = dict(progress, phase_index=first, phase_step=0, frozen=None, evaluated=[])
    print(f'Cooperation q{level} from step {expected[-1]}, inherited all original parameters', flush=True)
    return saved


def write_review(out):
    out = Path(out)
    rows = []
    for path in sorted((out/'evaluation').rglob('summary.json')):
        value = json.loads(path.read_text(encoding='utf8'))
        rows.extend(dict(r, evaluation=str(path.parent.relative_to(out/'evaluation'))) for r in value['rows'])
    delivered = [r for r in rows if 'actual_delivery' in r]
    plan_file = out/'plan.json'
    plan = json.loads(plan_file.read_text(encoding='utf8')) if plan_file.is_file() else {}
    def delivery_key(row):
        stage = Path(row['evaluation']).parts[0] if 'primary_test_step' in plan else None
        return (stage, row['scene'], str(row['layer']))
    delivery_summary = []
    for stage, scene, layer in sorted({delivery_key(r) for r in delivered}):
        trials = [r['actual_delivery'] for r in delivered if delivery_key(r) == (stage, scene, layer)]
        successes = [t for t in trials if t['status'] == 'success']
        metrics = ({k: sum(t['metrics'][k] for t in successes)/len(successes) for k in successes[0]['metrics']}
                   if successes else None)
        delivery_summary.append(dict(scene=scene, layer=layer, trials=len(trials),
            success_rate=len(successes)/len(trials), success_conditioned_metrics=metrics,
            mean_sent_channel_uses=sum(t['total_channel_uses'] for t in trials)/len(trials),
            **({'evaluation': stage} if stage else {})))
    review = dict(version=plan.get('version', FAMILY), rows=rows, actual_delivery=delivery_summary,
        cost_unit='complex_channel_use_per_delivery', selection='fixed_final')
    if 'training_mode' in plan:
        review.update(training_mode=plan['training_mode'], supervision_per_tier=plan['supervision_per_tier'])
    if 'local_response' in plan:
        review['local_response'] = plan['local_response']
    if 'q1_shape_supervision' in plan:
        review['q1_shape_supervision'] = plan['q1_shape_supervision']
    if 'attribute_supervision' in plan:
        review['attribute_supervision'] = plan['attribute_supervision']
    json_write(out/'review_summary.json', review)
    temporary = out/'review.tmp.tar.gz'
    with tarfile.open(temporary, 'w:gz') as archive:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix in ('.json', '.jsonl', '.png', '.md'):
                archive.add(p, arcname=str(p.relative_to(out)))
    temporary.replace(out/'review.tar.gz')


def main(args, max_updates=None):
    semantic, source, plan = prepare(args)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2)); return plan
    if args.stable_context_render:
        from .stable_raster import stable_rasterization
        with stable_rasterization(plan['render_stability']['bin_budget_bytes']):
            return run(args, max_updates, semantic, source, plan)
    return run(args, max_updates, semantic, source, plan)


def resume_plan(archived, requested):
    """q1 整场合批数只控制并行度，存档身份仍沿用起始计划。"""
    comparable = dict(requested)
    if requested.get('directional_protection') and requested.get('trained_rates') == [0, 8]:
        comparable.pop('q1_render_groups', None)
        if 'q1_render_groups' in archived:
            comparable['q1_render_groups'] = archived['q1_render_groups']
    if comparable != archived:
        raise ValueError('resume requires the same semantic checkpoint and experiment settings')
    return archived


def check_direction_bootstrap(saved, plan):
    """预训练的模型、优化器、随机数和视角轮换都沿用原组，只有渲染监督改变。"""
    from .directional_supervision import protocol
    expected = dict(plan, initialization=plan['initialization']['parent'])
    bootstrap, render = plan['schedule']
    scenes = len([s for s in plan['selected_scenes'] if s['role'] == 'train'])
    visits = context_visits(render['uniform_awgn_steps']//scenes, render['uniform_finite_steps']//scenes)
    expected['directional_protection'] = protocol(visits, scenes)
    resume_plan(saved['plan'], expected)
    progress = saved['progress']
    if (saved['family'] != plan['version'] or saved['optimizer'] is None
            or bootstrap['phase'] != 'bootstrap' or bootstrap['stage'] != 1 or progress['phase_index'] != 0
            or not 0 < progress['step'] == progress['phase_step'] <= bootstrap['steps']
            or 'direction_calibration' in progress):
        raise ValueError('动态方向监督必须从保留优化器的 q1 预训练存档开始')


def run(args, max_updates, semantic, source, plan):
    out = Path(args.out).resolve()
    if out.exists() and not args.resume:
        raise FileExistsError('use a new OUT or --resume')
    if args.resume:
        if not (out/'plan.json').exists():
            raise ValueError('resume requires the same semantic checkpoint and experiment settings')
        plan = resume_plan(json.loads((out/'plan.json').read_text(encoding='utf8')), plan)
    if args.resume and (out/'complete.json').exists():
        write_review(out); return json.loads((out/'complete.json').read_text(encoding='utf8'))
    if not Path(args.digital_python).is_file():
        raise FileNotFoundError('actual final side delivery requires --digital-python: '+args.digital_python)
    device = device_for(args.device)
    if device.type == 'cuda' and args.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device.index)
        print(f'PyTorch CUDA memory fraction: {args.memory_fraction}', flush=True)
    torch.set_num_threads(args.cpu_threads); seed_all(args.seed)
    model = LayeredAttributeCodec(semantic, LayerConfig(**plan['channel']))
    model.spatial_eval_groups = args.spatial_eval_groups
    if model.symbol_power is not None:
        initial_channel_sha256 = state_digest({
            k: v for k, v in model.state_dict().items() if k.startswith(('encoders.', 'decoders.'))
        })
    if args.q1_content_gate:
        # Preserve the ungated run's noise RNG stream when initializing the extra parameters.
        with torch.random.fork_rng(devices=[]):
            model.encoders[0] = GatedQ1Encoder(model.encoders[0], model.cfg.latent_dim)
    model.to(device)
    layers = model.layer_config.layer_count
    q1_only = args.q1_content_gate or args.q1_shape_supervision
    if q1_only or args.through_tier is not None:
        delivery_layers = list(range(1, (1 if q1_only else args.through_tier)+1))
        if args.attribute_context:
            delivery_layers.append('mixed')
    else:
        delivery_layers = [*range(1, layers+1), 'mixed']
    paired_power = model.symbol_power is not None
    out.mkdir(parents=True, exist_ok=True); json_write(out/'plan.json', plan)
    if args.grouped_attribute_supervision:
        print(f'Grouped supervision | per tier: {args.bootstrap_steps} attribute + {args.render_steps} render updates; '
              f'render validation every {args.validate_every} updates; total: {plan["total_updates"]}', flush=True)
    (out/'metrics').mkdir(exist_ok=True)
    progress = dict(step=0, phase_index=0, phase_step=0, cycles={}, evaluated=[], frozen=None)
    saved = None
    if args.resume:
        saved = torch.load(out/'checkpoints/latest.pt', map_location='cpu', weights_only=True)
        if saved['family'] != plan['version'] or saved['plan'] != plan:
            raise ValueError('checkpoint identity mismatch')
        model.load_state_dict(saved['state']); progress = saved['progress']
        log = out/'metrics/loss.jsonl'
        if log.exists():
            lines = [line for line in log.read_text().splitlines() if json.loads(line)['step'] <= progress['step']]
            log.write_text(''.join(line+'\n' for line in lines), encoding='utf8')
    elif args.split_q1_prediction_from or args.nested_from:
        saved = fork_q1_prediction(model, out, plan)
        progress = saved['progress']
        json_write(out/'wire_calibration.json', progress['wire_calibration'])
    elif args.dynamic_direction_from:
        saved = torch.load(plan['initialization']['direction_bootstrap'], map_location='cpu', weights_only=True)
        check_direction_bootstrap(saved, plan)
        model.load_state_dict(saved['state'])
        progress = saved['progress']
        json_write(out/'wire_calibration.json', progress['wire_calibration'])
    elif args.cooperative_from:
        saved = fork_cooperation(model, args.cooperative_from, plan)
        progress = saved['progress']
    elif isinstance(plan['initialization'], dict) and 'q1_checkpoint' in plan['initialization']:
        saved = fork_q1(model, plan['initialization']['q1_checkpoint'], plan)
        progress = saved['progress']
    host = ChannelHost(out, device=device, memory_fraction=args.memory_fraction)
    host.headroom('loading')
    host.check_gpu(progress['step'])
    contrast = None
    if args.render_contrast:
        from .render_contrast import reference_model
        contrast = reference_model(args.contrast_reference, plan, device)

    def load_scene(spec):
        old = source['scene_records'][spec['name']]
        scene_args = argparse.Namespace(**source['plan']['settings'])
        scene_args.photo_pool = host.photos
        for key in ('resolution', 'images', 'white_background', 'blocks_per_batch', 'views_per_step'):
            setattr(scene_args, key, old[key])
        scene_args.validation_views = len(old['validation_view_names'])
        scene_args.test_views = len(old['test_view_names']); scene_args.net_bits_per_use = 2.
        raw, degree = read_ply(spec['ply'])
        scene = make_scene(spec, raw, degree, model, scene_args, out, old=old)
        if host.directory:
            scene.reference.max_cache_bytes = host.reference_limit
            host.photos.clear()
            host.record('loaded:'+scene.name)
        return scene, raw

    def frozen_cache(scene):
        response = bool(args.local_response_weight) and scene.spec['role'] == 'train'
        return host.cached_scene(model, scene, plan['semantic_slot'], response,
                                 lambda: cache_scene(model, scene, local_response=response))

    specs = plan['selected_scenes']
    # 留出场景只在最终测试时创建，避免提前常驻大点云和全部语义特征。
    train_scenes, train_raws = map(list, zip(*(load_scene(s) for s in specs if s['role'] == 'train')))
    scales = fit_loss_scales(train_raws)
    if args.grouped_attribute_supervision:
        scales.update(fit_color_scales(train_raws))
    del train_raws
    if saved and scales != saved['loss_scales']:
        raise ValueError('training-only loss scales changed')
    json_write(out/'attribute_statistics.json', scales)
    caches = {}
    for scene in train_scenes:
        print(f'Caching frozen {model.semantic.arm} latent: {scene.name}', flush=True)
        caches[scene.name] = frozen_cache(scene)
        if args.sensitive_subspace and progress['phase_index'] == 0:
            from .subspace_training import AttributeProbes
            print(f'缓存训练视角整场属性梯度 {scene.name}', flush=True)
            model.set_scene_geometry(scene.geometry)
            cache = caches[scene.name]
            with preserved_rng(device):
                cache['attribute_probes'] = AttributeProbes.build(
                    model, scene, cache, out/'training_cache'/f'{scene.name}_attribute_probes.pt',
                    plan['semantic_slot']['state_sha256'], args.seed+110003*len(caches))
        if args.q1_shape_supervision and scene.spec['role'] == 'train':
            print(f'Caching clean semantic visibility on {len(scene.cameras)} training cameras: {scene.name}', flush=True)
            with preserved_rng(device):
                caches[scene.name]['shape_teacher'] = ShapeTeacher.build(model, scene, caches[scene.name],
                    out/'training_cache'/f'{scene.name}_visibility.pt', plan['semantic_slot']['state_sha256'])
    from .progressive_attribute_preflight import verify_execution
    check_layers = max(layer for layer in delivery_layers if isinstance(layer, int))
    print(f'Checking {check_layers} prefixes and received-file decoding on {device}', flush=True)
    execution_check = verify_execution(model, train_scenes[0], caches[train_scenes[0].name]['batches'],
                                       args, out, max_layer=check_layers)
    if args.directional_protection and args.through_tier == 1:
        execution_check.update(q1_render_groups=args.q1_render_groups, memory_fraction=args.memory_fraction,
                               resumed_at=progress['step'])
        print(f"q1 起始步 {progress['step']}，整场渲染每次合并 {args.q1_render_groups} 批", flush=True)
    if max(args.spatial_render_groups, args.spatial_eval_groups) > 1:
        execution_check.update(spatial_render_groups=args.spatial_render_groups, spatial_eval_groups=args.spatial_eval_groups,
                               memory_fraction=args.memory_fraction, resumed_at=progress['step'])
        print(f"起始步 {progress['step']}，整场渲染合并 {args.spatial_render_groups} 批，"
              f"验证合并 {args.spatial_eval_groups} 批", flush=True)
    if paired_power:
        execution_check['initial_channel_sha256'] = initial_channel_sha256
    json_write(out/'execution_check.json', execution_check)
    from comparison_baselines.run import _execute
    _execute(args.digital_python, 'comparison_baselines.digital_link',
             ['self-test', '--device', args.digital_device, '--snr-db', 30], out/'digital_preflight.log')
    host.record('ready')
    host.check_gpu(progress['step'])
    staged = None
    if args.channel_prefix_feedback:
        from .channel_prefix_training import ChannelRuntime, restore_render_adam, rotation, upper_tiers
        staged = ChannelRuntime(model, train_scenes, caches, scales, args, out, train_update)
        if args.nested_from:
            from .nested_layouts import LayoutBank
            staged.bank = LayoutBank(plan['nested_layouts'], train_scenes)
    if args.joint_direction and device.type == 'cuda':
        from .joint_direction_profile import prepare_runtime
        if args.profile_joint:
            return prepare_runtime(model, train_scenes, caches, scales, args, out, train_update)
        prepare_runtime(model, train_scenes, caches, scales, args, out)
    cycles = {}
    tier_phases = {}
    for pi, phase in enumerate(plan['schedule']):
        joint = phase['stage'] == 'joint'
        tiers = range(1, layers+1) if joint else (phase['stage'],)
        tier_phases[pi] = []
        for tier in tiers:
            # Match the frozen run's camera cycle seed for each tier/objective pair.
            cycle_phase = 2*(tier-1)+pi if joint else (2*layers if args.three_tier_joint else phase.get('cycle', pi))
            tier_phases[pi].append((cycle_phase, dict(phase, stage=tier)))
            for scene in train_scenes:
                key = f'{cycle_phase}/{scene.name}'
                cycles[key] = RefinementViewCycle([str(c.image_name) for c in scene.cameras], args.seed,
                    scene.name, cycle_phase, progress['cycles'].get(key))
    perceptual = LPIPSEvaluator(device) if args.lpips else None
    if saved:
        restore_rng(saved['rng'])
    executed = 0
    optimizer = None
    def checkpoint(label='latest'):
        progress['cycles'] = {k: v.state_dict() for k, v in cycles.items()}
        save(out/'checkpoints'/f'{label}.pt', model, optimizer, progress, plan, scales)
    def validation(label, layers, mixed_cap=None):
        if label in progress['evaluated']:
            return
        if args.three_tier_scratch or args.three_tier_joint:
            print(f'Validation {label} at global step {progress["step"]}', flush=True)
        with host.validation(label, progress['step'], train_scenes, checkpoint), preserved_rng(device):
            for scene in train_scenes:
                rows = assess(model, scene, caches[scene.name]['batches'], args, out/'evaluation'/label/scene.name,
                              scope='validation', layers=layers, perceptual=perceptual,
                              mixed_cap=mixed_cap,
                              wire_ablation=args.wire_repair and any(label.endswith(f'_bootstrap_{n:05d}')
                                  for n in (2400, 4800, 9600)))
                if (args.three_tier_scratch or args.three_tier_joint) and rows:
                    awgn = {j: fmean(r['source_psnr'] for r in rows if r['path'] == 'awgn' and r['layer'] == j)
                            for j in layers}
                    details = ', '.join(
                        f'{j if j == "mixed" else model.layer_config.rates[j]}={value:.3f} dB'
                        for j, value in awgn.items())
                    gain = ''.join(f' | paired {model.layer_config.rates[a]}->{model.layer_config.rates[b]} '
                                   f'{awgn[b]-awgn[a]:+.3f} dB' for a, b in zip(layers, layers[1:])
                                   if isinstance(a, int) and isinstance(b, int))
                    print(f'{label} {scene.name} | AWGN mean PSNR {details}{gain}', flush=True)
                if args.sensitive_subspace and label == 'layer_01':
                    from .subspace_validation import audit
                    audit(model, scene, caches[scene.name]['batches'], args, out/'evaluation'/label/scene.name, rows)
                host.record('assessed:'+scene.name, progress['step'])
        progress['evaluated'].append(label); checkpoint()
    refresh_at = plan.get('wire_recalibration', {}).get('after_bootstrap_step')
    for pi in range(progress['phase_index'], len(plan['schedule'])):
        phase = plan['schedule'][pi]
        if args.joint_profile:
            profile = json.loads(args.joint_profile.read_text(encoding='utf8'))
            if profile['gpu'] != torch.cuda.get_device_name(device):
                raise ValueError('换卡后需要重新实测并行度')
            chosen = profile['tiers'][str(phase['stage'])]
            args.gpu_samples = bool(chosen['bootstrap_groups'])
            args.spatial_render_groups = chosen['render_groups']
            model.spatial_eval_groups = args.spatial_eval_groups = chosen['eval_groups']
            print(f"q{phase['stage']} GPU抽样 {args.gpu_samples}，每次合并渲染 {args.spatial_render_groups} 批，"
                  f"验证 {args.spatial_eval_groups} 批", flush=True)
            execution_check['runtime_by_tier'] = profile['tiers']
            json_write(out/'execution_check.json', execution_check)
        joint = phase['stage'] == 'joint'
        tasks = tier_phases[pi]
        optimizer = configure_stage(model, phase['stage'], phase['lr'])
        power = model.symbol_power[phase['stage']-1] if paired_power else None
        clean_steps = phase.get('finite_noiseless_steps', 0)
        visits = (context_visits(phase['uniform_awgn_steps']//len(train_scenes),
                                 phase['uniform_finite_steps']//len(train_scenes)) if args.attribute_context else None)
        if staged:
            visits = rotation(phase, args)
            upper = upper_tiers(phase, visits)
        feedback_visits = set()
        direction_steps = set()
        if args.sensitive_subspace:
            from .directional_supervision import selected_steps
            direction_steps = selected_steps(visits, len(train_scenes), dynamic=True)
            direction_cal = plan['directional_protection']
        elif args.directional_protection and phase['phase'] == 'render':
            from .directional_supervision import selected_steps
            direction_steps = selected_steps(visits, len(train_scenes), dynamic=bool(args.dynamic_direction_from))
            if args.dynamic_direction_from:
                direction_cal = dict(target_ratio=plan['directional_protection']['gradient_ratio'])
            else:
                direction_cal = progress.setdefault('direction_calibration', {}).setdefault(str(phase['stage']), {})
        contrast_visits = set()
        if contrast is not None:
            if phase['phase'] == 'render':
                contrast_visits = {v for v, (finite, _) in enumerate(visits, 1) if not finite}
            elif args.render_contrast in ('tx', 'tx_multi'):
                from .noise_render_feedback import selected_visits
                contrast_visits = selected_visits(visits)
        if args.noise_render_feedback and phase['phase'] == 'render':
            from .noise_render_feedback import selected_visits
            feedback_visits = selected_visits(visits)
        if saved and saved['optimizer'] is not None and pi == progress['phase_index']:
            optimizer.load_state_dict(saved['optimizer'])
        elif staged and phase.get('render_pass') == 2:
            restore_render_adam(out, phase, plan, optimizer, model=model)
        saved = None
        if progress['frozen'] is None:
            progress['frozen'] = frozen_digest(model)
        if progress['frozen'] != frozen_digest(model):
            raise RuntimeError('frozen modules changed at resume/stage transition')
        if args.wire_repair:
            tier = phase['stage']
            cal = progress.setdefault('wire_calibration', {})
            if str(tier) not in cal:
                model.wire_weight = 0.
                if args.surface_consistency:
                    model.surface_weight = 0.
                cal[str(tier)] = calibrate_wire_weight(model, train_scenes, caches, tier, scales, args)
                json_write(out/'wire_calibration.json', cal)
                checkpoint()
            model.wire_weight = cal[str(tier)]['weight']
            if args.surface_consistency:
                model.surface_weight = cal[str(tier)]['surface_weight']
                print(f"q{tier} surface weight {model.surface_weight:.8g}", flush=True)
            if refresh_at is not None:
                refreshed = phase['phase'] == 'render' or progress['phase_step'] >= refresh_at
                if cal[str(tier)].get('after_bootstrap_step') != (refresh_at if refreshed else None):
                    raise ValueError('存档的码字校准时机与训练进度不符')
                json_write(out/'wire_calibration.json', cal)
        if staged:
            staged.prepare(phase, cal)
        shape_weight = None
        if args.q1_shape_supervision:
            calibration = progress.setdefault('shape_calibration', {})
            kind = phase['phase']
            if kind not in calibration:
                calibration[kind] = calibrate_shape_weight(model, train_scenes, caches, kind, scales, args,
                                                           plan['q1_shape_supervision']['gradient_ratio'])
                checkpoint()
            shape_weight = calibration[kind]['weight']
            json_write(out/'shape_calibration.json', calibration)
            print(f'{kind}: fixed shape coefficient {shape_weight:.8g}', flush=True)
        def due_validation(step):
            # 存档可以落在整场验证之前。续训先补齐该步，再进行下一次更新。
            if not step:
                return
            current = [task['stage'] for _, task in tasks]
            render_step = step + phase.get('visit_offset', 0)*len(train_scenes)
            if phase['phase'] != 'bootstrap' and render_step % args.validate_every == 0 and step != phase['steps']:
                validation(f'monitor_{progress["step"]:06d}',
                           ['mixed'] if phase['phase'] == 'neighbor' else current)
            if phase['phase'] == 'bootstrap' and (step in plan.get('bootstrap_validation_steps', ()) or
                    (args.attribute_context and step == phase['steps'])):
                label = 'joint' if joint else f'layer_{phase["stage"]:02d}'
                if (args.noise_render_feedback or contrast is not None or args.joint_direction) and step == phase['steps']:
                    checkpoint(label+'_bootstrap')
                early_layout = (args.q2_sender_layout_from or args.cooperative_from) and step == min(plan['bootstrap_validation_steps'])
                check_mixed = args.attribute_context and (step == phase['steps'] or early_layout)
                validation(f'{label}_bootstrap_{step:05d}', current+(['mixed'] if check_mixed else []),
                           phase['stage'] if check_mixed else None)
                if args.dynamic_direction_from and step == phase['steps']:
                    checkpoint(label+'_bootstrap')

        due_validation(progress['phase_step'])
        for step in range(progress['phase_step']+1, phase['steps']+1):
            if step == 1 or step % (100 if phase['phase'] == 'bootstrap' else 5) == 0:
                host.headroom('train', progress['step'], train_scenes)
            if phase['phase'] != 'bootstrap' or step == 1 or step % 100 == 0:
                host.check_gpu(progress['step'], checkpoint)
            index = (step-1) % len(train_scenes); scene = train_scenes[index]
            visit = (step-1)//len(train_scenes)+1
            noiseless = visit*clean_steps//phase['steps'] > (visit-1)*clean_steps//phase['steps']
            mixed = False
            if visits is not None:
                noiseless, mixed = visits[visit-1]
            optimizer.zero_grad(set_to_none=True)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                if args.joint_direction or staged:
                    torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            if power is not None:
                power.collecting = power.strength_logit is not None
            results = {}
            for cycle_phase, task in tasks:
                tier = task['stage']
                cycle = cycles[f'{cycle_phase}/{scene.name}']
                cameras = [scene.cameras[i] for i in cycle.next(args.views_per_step)]
                if staged:
                    loss, metrics = staged.update(task, scene, cameras, cal, visit+task.get('visit_offset', 0),
                                                   upper[visit-1], mixed, noiseless, index, step)
                else:
                    loss, metrics = train_update(model, scene, caches[scene.name], task, visit, cameras, scales,
                                                 args, index, global_step=progress['step']+1, shape_weight=shape_weight,
                                                 noiseless=noiseless, mixed=mixed, feedback=visit in feedback_visits,
                                                 direction_calibration=direction_cal if step in direction_steps else None,
                                                 contrast=contrast if visit in contrast_visits else None)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'nonfinite training loss at layer {tier}')
                results[tier] = dict(loss=float(loss), views=[str(c.image_name) for c in cameras],
                                     coverage=cycle.coverage(), **metrics)
            if joint:
                # Each tier computes its own full-scene VJP. Reuse .grad to avoid retaining three render graphs.
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(len(tasks))
                metrics = dict(loss=fmean(r['loss'] for r in results.values()), tier_metrics=results)
            else:
                metrics = results[phase['stage']]
            if noiseless and power is not None:
                for param in power.parameters():
                    param.grad = None
            if args.directional_protection or args.joint_direction:
                protection = model.protection[phase['stage']-1]
                if noiseless:
                    # 即使解析梯度为零，Adam 动量也可能改变保护参数。
                    for param in protection.parameters():
                        param.grad = None
                elif step in (1, 2) or step % 250 == 0:
                    metrics['protection_grad_norm'] = float(torch.stack([
                        p.grad.square().sum() for p in protection.parameters() if p.grad is not None]).sum().sqrt())
            limit = (plan['render_stability']['render_parameter_grad_limit']
                     if args.stable_context_render and phase['phase'] == 'render' else float('inf'))
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                 limit, error_if_nonfinite=True)
            if (args.sensitive_subspace or args.joint_direction) and 'directional' in metrics:
                # 主梯度与方向增量相加后共用一次全局裁剪，两个分量乘同一系数。
                metrics['directional']['clip_factor'] = min(1., limit/(float(norm)+1.e-6))
            if args.spatial_content and (step == 1 or step % 250 == 0 or (
                    args.spatial_variant != 'base' and step == 2)):
                for side, mappings in [('tx', model.encoders), ('rx', model.decoders)]:
                    modules = mappings[phase['stage']-1].exchange
                    grads = [p.grad.detach().square().sum() for p in modules.parameters() if p.grad is not None]
                    metrics['spatial_content_'+side+'_grad_norm'] = float(torch.stack(grads).sum().sqrt()) if grads else 0.
                    if args.spatial_variant == 'noise' and side == 'rx':
                        grads = [m.noise.weight.grad for m in modules if m.noise.weight.grad is not None]
                        metrics['spatial_noise_rx_grad_norm'] = float(torch.stack(grads).norm()) if grads else 0.
                    if args.spatial_variant == 'split':
                        grads = [m.fuse[-1].weight.grad for m in modules if m.fuse[-1].weight.grad is not None]
                        if grads:
                            for name, g in zip(('own', 'peer'), torch.stack(grads).chunk(2, -1)):
                                metrics[f'spatial_{side}_{name}_readout_grad_norm'] = float(g.norm())
            if args.low_modulation_from and mixed:
                groups = model.attribute_context[phase['stage']-1].receiver.groups
                grads = [p.grad.detach().square().sum() for g in groups
                         for p in g.low_modulation.parameters() if p.grad is not None]
                metrics['low_modulation_grad_norm'] = float(torch.stack(grads).sum().sqrt()) if grads else 0.
            if args.message_mode != 'scalar12' and (step in (1, 2) or step % 250 == 0):
                layer = model.attribute_context[phase['stage']-1]
                for side, module in [('tx', layer.sender), ('rx', layer.receiver)]:
                    grads = [p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]
                    metrics['message_'+side+'_grad_norm'] = float(torch.stack(grads).sum().sqrt()) if grads else 0.
                    if args.message_mode == 'vector12':
                        gradients = [m.channel_score.weight.grad for m in module.groups]
                        metrics['channel_score_'+side+'_grad_norm'] = [
                            float(g.norm()) if g is not None else 0. for g in gradients]
                    if args.message_mode == tier_messages.MODE:
                        # [几何、DC、SH][段][头]，每侧合并为一次主机读取。
                        norms = []
                        for group in module.groups:
                            for band in group.bands:
                                g = band.output.weight.grad
                                norms.append(g.detach().unflatten(1, (tier_messages.HEADS, -1)).norm(dim=(0, 2))
                                             if g is not None else band.output.weight.new_zeros(tier_messages.HEADS))
                        metrics['band_head_'+side+'_grad_norm'] = torch.stack(norms).view(
                            len(module.groups), module.levels, tier_messages.HEADS).tolist()
            if args.cooperative_from and mixed:
                share = model.attribute_context[phase['stage']-1].cooperation
                for part, module in [('tx', share.tx), ('rx', share.rx)]:
                    values = [p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]
                    metrics['cooperative_'+part+'_grad_norm'] = float(torch.stack(values).sum().sqrt()) if values else 0.
            if math.isfinite(limit):
                metrics.update(grad_clipped=bool(norm > limit), grad_norm_limit=limit)
            optimizer.step()
            if power is not None:
                power.finish_step()
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                if args.joint_direction or staged:
                    metrics['update_peak_mib'] = max(metrics.get('peak_allocated_mib', 0.),
                                                     torch.cuda.max_memory_allocated(device)/2**20)
            progress['step'] += 1; progress['phase_step'] = step
            row = dict(step=progress['step'], phase=phase['phase'], layer=phase['stage'], phase_step=step,
                scene=scene.name, grad_norm=float(norm), seconds=time.perf_counter()-started, **metrics)
            if clean_steps:
                row['path'] = 'finite_noiseless' if noiseless else 'awgn'
            if visits is not None:
                row['layout'] = ('retention' if phase['stage'] == 1 else 'mixed') if mixed else 'uniform'
                if staged and mixed and phase['stage'] > 1 and phase['phase'] == 'render':
                    row['layout'] = 'mixed_full_support'
                if args.nested_from and mixed:
                    row['layout'] = 'nested_' + row['layout_kind']
            if power is not None and (step == 1 or step % 250 == 0):
                row['symbol_gains'] = power.gains().detach()[::2].tolist()
                if power.strength_logit is not None:
                    row['filter_strength'] = float(power.strength_logit.detach().sigmoid())
            append_json(out/'metrics/loss.jsonl', row)
            if step == 1 or step % 10 == 0:
                label = 'joint' if joint else f'layer {phase["stage"]}'
                detail = ', '.join(f'{model.layer_config.rates[tier]}={r["loss"]:.6g}'
                                   for tier, r in results.items()) if joint else ''
                if 'high_order_rgb_loss' in row:
                    detail = ', '.join(f'{name}={row[name+"_loss"]:.6g}' for name in FIELDS)
                    if args.grouped_latent_supervision:
                        detail = f'latent={row["latent_loss"]:.6g}, ' + detail
                    if 'render_loss' in row:
                        detail = f'render={row["render_loss"]:.6g}, aux={row["aux_loss"]:.6g} | {detail}'
                print(f'{label} {phase["phase"]} {step}/{phase["steps"]}: {scene.name}, loss={row["loss"]:.7g}, '
                      f'views={len(cameras)}, sec={row["seconds"]:.2f}'+(f' | {detail}' if detail else ''), flush=True)
            refresh = phase['phase'] == 'bootstrap' and step == refresh_at
            if refresh:
                refresh_wire_weight(model, train_scenes, caches, tier, scales, args, progress)
            if refresh or step % args.save_every == 0 or step == phase['steps'] or (staged and step == 1):
                if frozen_digest(model) != progress['frozen']:
                    raise RuntimeError('frozen semantic/prior channel layers changed')
                checkpoint()
                if refresh:
                    json_write(out/'wire_calibration.json', cal)
            due_validation(step)
            executed += 1
            if max_updates is not None and executed >= max_updates:
                checkpoint(); return dict(status='interrupted', step=progress['step'])
        if frozen_digest(model) != progress['frozen']:
            raise RuntimeError('completed phase changed frozen modules')
        if args.pause_after_q1_bootstrap and phase['phase'] == 'bootstrap' and phase['stage'] == 1:
            checkpoint('layer_01_bootstrap')
            print(f"q1 预训练与验证完成，第 {progress['step']} 步存档后暂停", flush=True)
            return dict(status='paused', step=progress['step'])
        if phase['phase'] != 'bootstrap':
            stage = phase['stage']
            label = 'joint_render' if joint else f'layer_{stage:02d}'
            if phase.get('render_pass') == 1:
                label = f'initial_{stage:02d}'
            checkpoint(label)
            checked = ['mixed'] if phase['phase'] == 'neighbor' else [task['stage'] for _, task in tasks]
            if args.three_tier_scratch and phase['phase'] == 'render' and stage > 1:
                checked = [stage-1, stage]
            if staged and (phase.get('render_pass') == 2 or stage == 3):
                checked = [1, 2, 3]
            validation(label, checked+(['mixed'] if args.attribute_context else []),
                       (3 if phase.get('render_pass') == 2 else stage) if args.attribute_context else None)
        progress.update(phase_index=pi+1, phase_step=0, frozen=None)
        optimizer = None; checkpoint()
        if args.stop_after_tier == phase['stage'] and phase['phase'] == 'render':
            return dict(status='tier_complete', step=progress['step'])
    if state_digest(model.semantic.state_dict()) != plan['semantic_slot']['state_sha256']:
        raise RuntimeError('semantic model changed')
    checkpoint('final')
    if args.nested_reference:
        from .nested_layouts import paired_validation
        with host.validation('nested', progress['step'], train_scenes), preserved_rng(device):
            paired_validation(model, train_scenes, caches, staged.bank, plan, args, out)
    with host.validation('final', progress['step'], train_scenes), preserved_rng(device):
        for spec in specs:
            if spec['role'] == 'train':
                scene = next(s for s in train_scenes if s.name == spec['name'])
                batches = caches[scene.name]['batches']
            else:
                scene, original = load_scene(spec)
                del original
                batches = frozen_cache(scene)['batches']
            assess(model, scene, batches, args, out/'evaluation/final'/scene.name,
                scope='test', layers=delivery_layers, perceptual=perceptual,
                actual=True, core_comparison=args.neighbor_steps > 0, paired_reconstruction=paired_power,
                mixed_cap=check_layers if args.attribute_context else None,
                wire_ablation=args.wire_repair)
            host.release([scene])
            del batches, scene
    complete = dict(status='complete', version=plan['version'], step=progress['step'], semantic_frozen_verified=True,
                    codec_id=model.identity(), rates=list(model.layer_config.rates), selection='fixed_final')
    if args.three_tier_joint:
        complete.update(training_mode=plan['training_mode'], supervision_per_tier=plan['supervision_per_tier'])
    if args.grouped_attribute_supervision:
        complete['attribute_supervision'] = plan['attribute_supervision']['mode']
    if args.q1_content_gate:
        complete.update(q1_content_gate=True, rates=[0, model.layer_config.rates[1]])
    if args.q1_shape_supervision:
        complete.update(q1_shape_supervision=True, rates=[0, model.layer_config.rates[1]],
                        shape_calibration=progress['shape_calibration'])
    if args.through_tier is not None:
        complete['rates'] = plan['trained_rates']
    json_write(out/'complete.json', complete); write_review(out)
    print(json.dumps(complete), flush=True)
    return complete


if __name__ == '__main__':
    main(parser().parse_args())
