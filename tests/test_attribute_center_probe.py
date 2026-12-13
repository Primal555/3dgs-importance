from types import SimpleNamespace

import torch

from gaussian_jscc.attribute_center_probe import batches, center_layout, decode_group, layouts, paired_effects, prepare
from gaussian_jscc.progressive_attribute_channel import THREE_RATES, LayerConfig, LayeredAttributeCodec
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_semantic_attribute_controls import model_data


def test_only_covered_quintets_switch_and_keep_budget():
    points = torch.arange(13).float()[None, :, None].expand(3, -1, 3)
    active = torch.ones(3, 13, dtype=torch.bool)
    active[1, 9:] = False
    ids = torch.arange(13)[None, None].expand(3, 13, -1).clone()
    ids[2] = torch.arange(13)[:, None]
    q = center_layout(points, active, ids)
    assert torch.equal(q[2], 2 * active[2].long())
    assert torch.equal(q[1, 5:], 2 * active[1, 5:].long())
    assert (q[0, 10:] == 2).all()
    assert (q == 3).sum() == 6 and (q == 1).sum() == 9
    plans = layouts(q)
    assert torch.equal(plans['31'].clamp_max(2), plans['21'])
    assert torch.equal(plans['32'].clamp_max(2), plans['22'])
    rates = torch.tensor(THREE_RATES)
    assert torch.equal(rates[q].sum(1), rates[plans['22']].sum(1))


@torch.inference_mode()
def test_prefixes_and_ledgers_match_four_independent_deliveries(tmp_path):
    torch.manual_seed(734)
    torch.set_num_threads(1)
    semantic, raw, geom, features, mask = model_data(PRIVATE_ONLY)
    model = LayeredAttributeCodec(semantic, LayerConfig(rates=THREE_RATES, hidden=16, neighbors=8,
                                 wire_repair=True, attribute_context=True)).eval()
    model.set_scene_geometry(geom)
    for layer in model.attribute_context:
        for group in layer.receiver.groups:
            group.output.weight.normal_(std=.1)
    ids = torch.arange(16).view(2, 8)
    scene = SimpleNamespace(groups=features.split(1), group_ids=ids.split(1), raw=raw, geometry=geom)
    cached = [torch.cat((f, model.semantic.encode(f, a)), -1)
              for f, a in zip(scene.groups, mask.split(1))]
    entries, accounts = prepare(model, scene, 10.)
    mix = torch.cat([entry[1] for entry in entries])
    other = mix.flatten() != 1
    for clean in (True, False):
        gen = torch.Generator().manual_seed(321)
        result = decode_group(model, scene, next(batches(entries)), 10., gen, clean)
        for k, q in layouts(mix).items():
            expected, _ = decode_cached(model, scene, cached, q.split(1), 10., 321, noiseless=clean)
            torch.testing.assert_close(result[k], expected)
            _, cost = export_packet(model, scene, cached, q.split(1), 10., 321,
                                    tmp_path/f'{k}_{clean}', noiseless=clean)
            assert accounts[k]['finite_accounting' if clean else 'accounting'] == cost
        for key in ('31_cap_attribute', '31_cap_all', '31_base_only', '32_cap_all'):
            assert torch.equal(result[key][other], result[key[:2]][other])
        assert torch.equal(result['31_cap_all'][~other], result['21'][~other])
        assert torch.equal(result['32_cap_all'][~other], result['22'][~other])


def test_interaction_uses_the_difference_in_linear_distortion():
    values = {'22': 10, '32': 7, '21': 15, '31': 9, '31_cap_attribute': 10,
              '31_cap_all': 11, '32_cap_all': 7, '31_base_only': 13}
    effects = paired_effects({k: {'source_mse': v} for k, v in values.items()}, 'source_mse')
    assert effects['interaction'] == 3
    assert effects['concentration'] == 1
    assert effects['q3_to_q1_total'] == 2
