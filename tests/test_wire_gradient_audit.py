from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as train
from gaussian_jscc import wire_gradient_audit as audit
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import configure_stage, state_digest
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import content, activate
from test_wire_prefix_repair import pair


def test_adam_direction_matches_clipped_next_step():
    p = torch.nn.Parameter(torch.randn(9, dtype=torch.double))
    opt = torch.optim.Adam([p], lr=1.e-5)
    p.grad = torch.randn_like(p)
    opt.step()
    start = p.detach().clone()
    g = torch.randn_like(p)
    predicted = audit.adam_direction(opt, [p], g, .23)
    assert torch.equal(start, p) and opt.state[p]['step'] == 1
    p.grad = .23*g
    opt.step()
    torch.testing.assert_close(start-p, predicted, rtol=1.e-8, atol=1.e-14)


@pytest.mark.parametrize('tier,mixed', [(1, False), (2, True), (3, False)])
def test_replay_matches_direct_image_gradient(content, tier, mixed):
    model, geom, f, q = content
    activate(model)
    raw = to_raw(f.flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(name='fixture', geometry=geom, groups=[f],
        group_ids=[torch.arange(q.numel()).reshape_as(q)], raw=raw, degree=3,
        white_background=False, cameras=views, reference=Reference(raw))
    args = train.parser().parse_args(['--out', 'unused', '--local-response-weight', '.1'])
    scales = train.fit_loss_scales([raw])
    opt = configure_stage(model, tier, 1.e-5)
    model.wire_weight = .027
    params = tuple(model.wire_repair.layers[tier-1].context.parameters())
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()
    before = state_digest(model.state_dict())
    q = q.clamp_max(tier) if mixed else torch.full_like(q, tier)
    data = train.masked_batch(model, f, q, local_response=True)
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        row = audit.probe(model, opt, tier, scene, [data], [q], views, args, scales, 412, 24.)
    assert state_digest(model.state_dict()) == before
    assert all(opt.state[p]['step'] == 1 for p in params)
    train.seed_all(412)
    centers = torch.stack([c.camera_center for c in views])
    decoded, aux, terms = train.batch_objective(model, scene, data, q, views, scales, args,
                                               response_centers=centers, response_seed=412+900001)
    objective = train.PerceptualImageObjective('mse_ssim', args.ssim_weight, 'cpu')
    render = sum(objective(synthetic_render(decoded, c), scene.reference.get(c, 'cpu'))[0]
                 for c in views)/len(views)
    def grad(x):
        return audit.flatten(torch.autograd.grad(x, params, retain_graph=True)).double()
    true = audit.compare(grad(model.wire_weight*terms['wire_mse']), grad(render))
    assert row['against']['render'] == pytest.approx(true, rel=2.e-4, abs=1.e-7)
    torch.testing.assert_close(audit.flatten(p.grad for p in params).double(), grad(render+aux))
    assert row['adam_step_change'] > 0
