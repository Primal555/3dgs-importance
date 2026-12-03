"""Training-camera supervision for the shape recovered from a noisy prefix."""
from itertools import accumulate

import torch

from .data import to_raw
from .render_objective import MultiViewRenderTask, spaced_indices
from .rendering import RenderReference
from .response_value_features import project_ellipses


def shape_scene(recovered, clean):
    """Only log scales and quaternion are differentiable; both images share appearance and XYZ."""
    clean = clean.detach()
    return torch.cat((clean[:, :4], recovered[:, 4:11], clean[:, 11:]), dim=-1)


def ellipse_distortion(a, b):
    """Integral of squared equal-center Gaussian footprints divided by their summed squared integrals."""
    def area(c):
        return (c[:, 0, 0] * c[:, 1, 1] - c[:, 0, 1] * c[:, 1, 0]).clamp_min(1e-30).sqrt()

    sa, sb = area(a), area(b)
    overlap = 4 * sa * sb / (area(a+b) * (sa+sb))
    return (1-overlap).clamp(0, 1)


@torch.enable_grad()
def visible_mass(raw, camera, degree, white):
    # d(sum of red pixels)/d(red of point i) equals its summed transmittance times alpha.
    from .rendering import render
    colors = torch.full_like(raw[:, :3], .5, requires_grad=True)
    image = render(raw.detach(), camera, degree, white, colors=colors)
    gradient, = torch.autograd.grad(image[0].sum(), colors)
    mass = gradient[:, 0].detach()
    if not torch.isfinite(mass).all() or (mass < -1e-6).any():
        raise ValueError('invalid visible contribution from the training renderer')
    return mass.clamp_min(0).contiguous().cpu()


class ShapeTeacher:
    def __init__(self, raw, masses, lengths, degree, white):
        self.reference = RenderReference(raw, degree, white)
        self.masses = masses
        self.offsets = [0, *accumulate(lengths)]
        if self.offsets[-1] != len(raw) or any(row.shape != (len(raw),) for row in masses.values()):
            raise ValueError('shape teacher rows must follow the training Morton blocks')

    @classmethod
    @torch.no_grad()
    def build(cls, model, scene, cache, visibility_file, semantic_id):
        device = next(model.parameters()).device
        start = 59 + model.cfg.latent_dim
        rows = [to_raw(data[..., start:][ids >= 0].to(device), scene.geometry, model).cpu()
                for data, ids in zip(cache['training_batches'], scene.group_ids)]
        raw = torch.cat(rows)
        if len(raw) != len(scene.raw) or raw.shape[1] != scene.raw.shape[1]:
            raise ValueError('missing frozen semantic shape targets')
        cameras = scene.cameras
        names = [str(c.image_name) for c in cameras]
        held = {str(c.image_name) for c in scene.val_cameras + scene.test_cameras}
        if not cameras or len(set(names)) != len(names) or set(names) & held:
            raise ValueError('shape teacher needs disjoint training cameras')
        identity = dict(version=1, semantic=semantic_id, scene=scene.record['fingerprint'],
                        cameras=scene.record['camera_fingerprints']['train'], names=names, count=len(raw))
        if visibility_file.is_file():
            saved = torch.load(visibility_file, map_location='cpu', weights_only=True)
            if saved['identity'] != identity or set(saved['masses']) != set(names):
                raise ValueError('visibility cache and frozen semantic training scene differ')
            masses = saved['masses']
        else:
            on_device = raw.to(device)
            masses = {name: visible_mass(on_device, c, scene.degree, scene.white_background)
                      for name, c in zip(names, cameras)}
            if not any(weight.any() for weight in masses.values()):
                raise ValueError('clean semantic scene has no visible training footprints')
            visibility_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = visibility_file.with_suffix('.tmp')
            torch.save(dict(identity=identity, masses=masses), temporary)
            temporary.replace(visibility_file)
        return cls(raw, masses, [len(b) for b in cache['blocks']], scene.degree, scene.white_background)

    def coverage(self, recovered, block_indices, cameras):
        rows = torch.cat([torch.arange(self.offsets[i], self.offsets[i+1]) for i in block_indices])
        target = self.reference.raw[rows].to(recovered)
        if recovered.shape != target.shape or not torch.equal(recovered[:, :3].detach(), target[:, :3]):
            raise ValueError('shape teacher and received Gaussian rows or delivered coordinates differ')
        candidate = shape_scene(recovered, target)
        numerator = recovered[:, 4:11].sum().double()*0
        denominator = numerator.detach().clone()
        for index in spaced_indices(len(cameras), min(4, len(cameras))):
            camera = cameras[index]
            weight = self.masses[str(camera.image_name)][rows].to(recovered.device)
            visible = weight > 0
            if visible.any():
                pred_cov = project_ellipses(candidate[visible], camera)[1]
                with torch.no_grad():
                    target_cov = project_ellipses(target[visible], camera)[1]
                numerator = numerator + (ellipse_distortion(pred_cov, target_cov)*weight[visible]).sum()
                denominator = denominator + weight[visible].double().sum()
        return (numerator / denominator.clamp_min(1e-20)).to(recovered.dtype)


class ShapeRenderTask:
    def __init__(self, base, teacher, weight):
        self.base = base
        self.teacher = teacher
        self.weight = weight
        self.shape = MultiViewRenderTask(base.cameras, teacher.reference, base.degree, base.white_background)
        self.metrics = {}

    def __call__(self, scene):
        hybrid = shape_scene(scene, self.teacher.reference.raw.to(scene))
        return self.base(scene) + self.weight * self.shape(hybrid)

    def backward_scene(self, scene):
        base_loss = self.base.backward_scene(scene)
        clean = self.teacher.reference.raw.to(scene)
        if clean.shape != scene.shape or not torch.equal(clean[:, :3], scene[:, :3].detach()):
            raise ValueError('shape render needs the same received coordinates and row order')
        hybrid = shape_scene(scene.detach(), clean).requires_grad_()
        del clean
        shape_loss = self.shape.backward_scene(hybrid)
        original, extra = scene.grad[:, 4:11], hybrid.grad[:, 4:11]
        self.metrics = dict(shape_render_mse=float(shape_loss), shape_render_weight=self.weight,
                            original_render_shape_grad_norm=float(original.norm()),
                            unit_render_shape_grad_norm=float(extra.norm()))
        original.add_(extra, alpha=self.weight)
        return base_loss + self.weight * shape_loss
