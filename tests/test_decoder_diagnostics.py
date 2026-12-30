from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import torch

from gaussian_jscc.decoder_crosscheck import DECODER, paired_rows, publish, swap_decoder
from gaussian_jscc.decoder_interference import TASKS, decoder_outputs, finite_groups, gradient_report, simulate
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY, SemanticAttributeCodec, make_config


class DecoderDiagnostics(unittest.TestCase):
    def test_finite_groups_only_reuse_matching_training_device(self):
        sizes = dict(q1=6, q2=6, q3=4, mixed=2, clean=4)
        with TemporaryDirectory() as name:
            pair = Path(name)
            self.assertEqual(finite_groups(pair, 'A', sizes), {})
            publish(pair/'profile_control/profile.json', dict(gpu='A'))
            publish(pair/'control/runtime_sizes.json',
                    dict(reason='CUDA OOM', sizes=dict(sizes, q1=3, q2=3, clean=1)))
            self.assertEqual(finite_groups(pair, 'B', sizes), {})
            self.assertEqual(finite_groups(pair, 'A', sizes), dict(q1=3, q2=3, q3=4, mixed=2))
            self.assertEqual(sizes['q1'], 6)

    def test_complete_channel_and_fixed_encoder(self):
        state = {k: torch.tensor([1.]) for k in (
            'encoders.0.weight', 'decoders.2.weight', 'wire_repair.layers.1.weight',
            'attribute_context.0.bias', 'semantic.semantic_encoder.b', DECODER+'a')}
        other = deepcopy(state)
        for key in state:
            if not key.startswith('semantic.semantic_encoder.'):
                other[key].mul_(2.)
        combined = swap_decoder(state, other)
        for key in state:
            self.assertEqual(combined[key].item(), 2. if key.startswith(DECODER) else 1.)
        other['semantic.semantic_encoder.b'].add_(.01)
        with self.assertRaises(ValueError):
            swap_decoder(state, other)

    def test_paired_conditions(self):
        row = dict(layer=1, path='awgn', trial=0, seed=1042)
        record = dict(views=['a', 'b'], rows=[row], scope='validation')
        self.assertEqual(len(paired_rows(record, record)), 1)
        for changed in (dict(views=['b','a']), dict(rows=[dict(row, seed=1043)]),
                        dict(rows=[row, row]), dict(scope='test')):
            with self.assertRaises(ValueError):
                paired_rows(record, dict(record, **changed))

    def test_separate_clean_task(self):
        prefix = DECODER+'branches.'
        rows = {task: {prefix+'geometry.input.weight': torch.tensor(
            [0., 1.] if task == 'clean' else [-1., 0.] if task == 'q1' else [1., 0.]),
                       prefix+'sh.spatial_context.fp0.fuse.bias': torch.zeros(1)}
                for task in TASKS}
        modules = gradient_report(rows)['modules']
        self.assertIn('sh/spatial_context.fp0', modules)
        self.assertEqual(modules['geometry/input']['primary']['cosine'][1][2], -1.)
        self.assertAlmostEqual(modules['all']['joint']['cosine'][1][2], 0.)
        self.assertEqual(modules['sh']['primary']['norm'][1], 0.)
        self.assertEqual(modules['geometry']['joint']['norm'][0], 1.)

    def test_single_adam_step_is_independent_and_restored(self):
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(model.parameters(), lr=.015)
        model(torch.ones(1, 2)).sum().backward()
        opt.step()
        saved = deepcopy(dict(state=model.state_dict(), optimizer=opt.state_dict()))
        signal = {'weight': torch.tensor([[2., -1.]])}
        photo = {'weight': torch.tensor([[1., 2.]])}
        first, norm = simulate(model, opt, saved, signal, photo, 1.)
        self.assertAlmostEqual(norm, 10.**.5, places=5)
        self.assertTrue(torch.equal(first['bias'], saved['state']['bias']))
        self.assertTrue(torch.equal(model.weight, saved['state']['weight']))
        simulate(model, opt, saved, {'bias': torch.ones(1)}, {}, 1.)
        second, _ = simulate(model, opt, saved, signal, photo, 1.)
        self.assertTrue(torch.equal(first['weight'], second['weight']))
        self.assertEqual(saved['optimizer']['state'][0]['step'].item(), 1.)
        opt.load_state_dict(deepcopy(saved['optimizer']))
        model.weight.grad = signal['weight']+photo['weight']
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        self.assertTrue(torch.equal(first['weight'], model.weight))

    @torch.no_grad()
    def test_shared_geometry_identical_to_separate_decoding(self):
        semantic = SemanticAttributeCodec(PRIVATE_ONLY, make_config(128, 16)).eval()
        semantic.set_scene_geometry(SimpleNamespace(span=torch.tensor([1., 2., 3.])))
        initial = deepcopy(semantic.semantic_decoder.state_dict())
        changed = {k: v+.002 for k, v in initial.items()}
        y = torch.randn(2, 12, 128)
        xyz = torch.rand(2, 12, 3)
        mask = torch.arange(24).reshape(2, 12) % 4 != 0
        rows = list(decoder_outputs(semantic, [(y, mask, xyz)], {'a': initial, 'b': changed}))
        self.assertEqual([k for k, _ in rows], ['a', 'b'])
        self.assertTrue(torch.equal(rows[0][1], semantic.decode(y, mask, xyz)[mask]))
        semantic.semantic_decoder.load_state_dict(changed)
        self.assertTrue(torch.equal(rows[1][1], semantic.decode(y, mask, xyz)[mask]))


if __name__ == '__main__':
    unittest.main()
