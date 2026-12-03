"""Use calibration-camera renders at the sender to protect clean semantic shape."""
import math
from types import SimpleNamespace

import torch

from .data import to_raw
from .position_delivery import delivered_positions
from .progressive_attribute_channel import sender_batches
from .progressive_attribute_evaluation import decode_cached
from .progressive_shape_precoding import equal_energy_step
from .render_objective import MultiViewRenderTask, spaced_indices
from .rendering import RenderReference
from .semantic_attribute_codec import log_shape


class RenderShapePrecoding:
    def __init__(self, model, scene, cached, layouts, snr, seed, *, steps, angle, blocks_per_solve):
        if steps < 1 or not 0 < steps * angle < math.pi or blocks_per_solve < 1:
            raise ValueError('invalid render-guided q3 symbol refinement settings')
        if not scene.cameras or model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('render-guided sender needs calibration poses and a frozen codec')
        self.model, self.scene, self.cached, self.layouts = model, scene, cached, layouts
        self.steps, self.angle, self.blocks_per_solve = steps, angle, blocks_per_solve
        self.snr, self.seed = snr, seed
        self.device = next(model.parameters()).device
        self.cache, self.statistics = {}, []
        self.guidance = None

    def _batches(self):
        batches = []
        self.model.set_scene_geometry(self.scene.geometry)
        for data, q, first, _ in sender_batches(self.cached, self.layouts):
            data, q = data.to(self.device), q.to(self.device)
            if not (q[q > 0] == 3).all():
                raise ValueError('render-guided sender expects uniform q3')
            signal, gains = self.model.encode(data[..., 59:], q, self.snr, first_block=first)
            xyz = delivered_positions(data[..., :3], q, self.model.cfg)
            split = self.model.prefix_widths[2]
            for i in range(0, len(q), self.blocks_per_solve):
                group = slice(i, i+self.blocks_per_solve)
                batches.append(SimpleNamespace(first=first+i, q=q[group].cpu(), gains=gains[group].cpu(),
                    xyz=xyz[group].cpu(), prefix=signal[group, :, :split].contiguous().cpu(),
                    initial=signal[group, :, split:].contiguous().cpu(), points=int((q[group] > 0).sum())))
        return batches

    def _decode(self, batch, increment):
        q, xyz = batch.q.to(self.device), batch.xyz.to(self.device)
        signal = torch.cat((batch.prefix.to(self.device), increment), -1)
        latent, _ = self.model.receive(signal, batch.gains.to(self.device), q, xyz, self.snr)
        pred = self.model.semantic.decode(latent, q > 0, xyz)
        return to_raw(pred[q > 0], self.scene.geometry, self.model)

    def _direction(self, batches, increments, image_gradient):
        gradients, speeds = [], []
        offset = 0
        for batch, tail in zip(batches, increments):
            with torch.enable_grad():
                variable = tail.to(self.device).detach().requires_grad_()
                raw = self._decode(batch, variable)
                upstream = image_gradient[offset:offset+batch.points].to(self.device)
                gradient, = torch.autograd.grad(raw, variable, upstream)
            gradient = gradient.detach().cpu().masked_fill((batch.q == 0)[..., None], 0)
            energy = tail.square().sum((1, 2), keepdim=True).clamp_min(1e-20)
            tangent = gradient - tail * (gradient * tail).sum((1, 2), keepdim=True) / energy
            speeds.append(torch.linalg.vector_norm(tangent, dim=(1, 2), keepdim=True) / energy.sqrt())
            gradients.append(gradient)
            offset += batch.points
        if offset != len(image_gradient):
            raise ValueError('image gradient does not align with the decoded packet')
        values = torch.cat(speeds).flatten()
        if not torch.isfinite(values).all():
            raise ValueError('nonfinite render gradient')
        if not (values > 0).any():
            return None
        # A common gradient step retains relative block importance. Clip angular
        # motion at the 90th percentile so a few blocks do not set the step for all.
        scale = torch.quantile(values[values > 0], .9).clamp_min(1e-20)
        return [(g, (v/scale).clamp_max(1)) for g, v in zip(gradients, speeds)]

    def _scene_raw(self, batches, increments):
        return torch.cat([self._decode(b, t.to(self.device)).cpu() for b, t in zip(batches, increments)])

    @torch.no_grad()
    def prepare(self):
        batches = self._batches()
        current = [b.initial for b in batches]
        base = self._scene_raw(batches, current)
        clean, _ = decode_cached(self.model, self.scene, self.cached, self.layouts, self.snr, self.seed, clean=True)
        if base.shape != clean.shape or not torch.equal(base[:, :3], clean[:, :3]):
            raise ValueError('clean and finite Gaussians are not row-aligned')
        target = base.clone()
        target[:, 4:11] = clean[:, 4:11]
        refs = RenderReference(target, self.scene.degree, self.scene.white_background)
        poses = self.scene.cameras
        cameras = [poses[i] for i in spaced_indices(len(poses), min(32, len(poses)))]
        names = [str(c.image_name) for c in cameras]
        excluded = {str(c.image_name) for c in self.scene.val_cameras + self.scene.test_cameras}
        if set(names) & excluded or len(set(names)) != len(names):
            raise ValueError('calibration cameras overlap evaluation cameras')
        task = MultiViewRenderTask(cameras, refs, self.scene.degree, self.scene.white_background)
        raw = base
        losses, proposals = [], []
        radius = self.angle
        for step in range(1, self.steps + 1):
            leaf = raw.to(self.device).detach().requires_grad_()
            with torch.enable_grad():
                start_loss = float(task.backward_scene(leaf))
            if not math.isfinite(start_loss):
                raise ValueError('nonfinite calibration distortion')
            if not losses:
                losses.append(start_loss)
            direction = self._direction(batches, current, leaf.grad.cpu())
            del leaf
            if direction is None:
                break
            # A normalized angular step can overshoot in highly visible blocks.
            # Backtrack on the same training-camera objective before spending a step.
            for attempt in range(9):
                candidate = [equal_energy_step(t, g, b.q > 0, radius * scale)
                             for b, t, (g, scale) in zip(batches, current, direction)]
                candidate_raw = self._scene_raw(batches, candidate)
                loss = float(task(candidate_raw.to(self.device)))
                if not math.isfinite(loss):
                    raise ValueError('nonfinite calibration distortion')
                proposals.append(dict(step=step, angle=radius, mse=loss))
                print(f'{self.scene.name} sender step {step} try {attempt+1}: '
                      f'angle {radius:.7g}, calibration MSE {start_loss:.8f} -> {loss:.8f}', flush=True)
                if loss < losses[-1]:
                    current, raw = candidate, candidate_raw
                    losses.append(loss)
                    radius = min(self.angle, 2 * radius)
                    break
                radius *= .25
            else:
                break

        self.guidance = dict(calibration_views=names, target='baseline q3 scene with clean semantic scales and rotation',
                             calibration_mse=losses, proposals=proposals, selected_step=len(losses)-1)
        start = 0
        for batch, tail in zip(batches, current):
            initial = batch.initial
            e0, e1 = (v.square().sum((1, 2)) for v in (initial, tail))
            torch.testing.assert_close(e0, e1, rtol=3e-6, atol=1e-7)
            motion = torch.linalg.vector_norm(tail-initial, dim=(1, 2)) / e0.sqrt().clamp_min(1e-10)
            if float(motion.max()) > 2 * math.sin(self.steps*self.angle/2) + 1e-5:
                raise ValueError('render-guided increment exceeded its displacement budget')
            span = slice(start, start+batch.points)
            ref = log_shape(clean[span])
            self.statistics.append(dict(points=batch.points, blocks=len(batch.q),
                shape_before_sum=float((log_shape(base[span])-ref).square().sum()/9),
                shape_after_sum=float((log_shape(raw[span])-ref).square().sum()/9),
                max_relative_displacement=float(motion.max()),
                max_relative_energy_error=float(((e1-e0).abs()/e0.clamp_min(1e-10)).max())))
            self.cache[batch.first] = tail
            start += batch.points

    def __call__(self, data, q, symbols, gains, snr, first_block):
        tail = torch.cat([self.cache[first_block+i] for i in range(0, len(q), self.blocks_per_solve)])
        return torch.cat((symbols[..., :self.model.prefix_widths[2]], tail.to(symbols)), -1)
