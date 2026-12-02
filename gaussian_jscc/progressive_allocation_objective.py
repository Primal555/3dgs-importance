"""Use the two image predictions and targets of the alternating clean-photo checkpoint."""
import torch
from .allocation_distortion import ComponentRenderTask, ImageDistortion
from .budgeted_allocation_kernel import timing


class CleanPhotoDistortion(ImageDistortion):
    rgb_key = 'allocation_rgb_mse'
    distortion_key = 'allocation_distortion'

    def __init__(self, mode, lambda_s, clean_weight):
        super().__init__(mode, lambda_s)
        self.clean_weight = clean_weight

    def identity(self):
        return dict(**super().identity(), clean_photo_weight=self.clean_weight,
                    channel_target='source PLY rendering', clean_target='original photo with the same keep mask')

    def with_clean(self, source_rgb, structure, clean_photo_mse):
        rgb = source_rgb + self.clean_weight*clean_photo_mse
        return dict(clean_photo_mse=clean_photo_mse, allocation_rgb_mse=rgb,
                    allocation_distortion=rgb+self.lambda_s*structure)


def branch_scene(scene, clean=False):
    """Two complete Gaussian reconstructions share one hard existence gate."""
    width = (scene.shape[1]-1)//2
    attributes = scene[:, width:-1] if clean else scene[:, :width]
    return torch.cat((attributes, scene[:, -1:]), -1)


class CleanPhotoRenderTask(ComponentRenderTask):
    def component_gradient(self, scene, timings=None):
        from .rendering import render
        channel = branch_scene(scene).detach().requires_grad_(True)
        super().component_gradient(channel, timings)
        clean = branch_scene(scene, clean=True).detach().requires_grad_(True)
        width = clean.shape[1]-1
        gradients = [torch.zeros_like(scene), torch.zeros_like(scene)]
        for grad, source in zip(gradients, self.component_upstream):
            grad[:, :width] = source[:, :-1]
            grad[:, -1] = source[:, -1]
        self.keep = scene[:, -1].detach().clone()
        self.clean_views = []
        photo_losses = []
        for camera in self.cameras:
            with timing(timings, 'clean_photo_render_seconds'):
                image = render(clean[:, :-1], camera, self.degree, self.white_background, existence=clean[:, -1])
                photo = camera.original_image[:3].to(image).detach()
                if photo.shape != image.shape:
                    raise ValueError('clean reconstruction and photo must share camera and resolution')
                loss = (image.double()-photo.double()).square().mean()
                part, = torch.autograd.grad(loss+clean.sum()*0, clean)
                scale = self.distortion.clean_weight/len(self.cameras)
                gradients[0][:, width:-1].add_(part[:, :-1], alpha=scale)
                gradients[0][:, -1].add_(part[:, -1], alpha=scale)
                self.clean_views.append((image.detach(), photo))
                photo_losses.append(float(loss.detach()))
        self.component_upstream = gradients
        self.stats.update(self.distortion.with_clean(self.stats['source_mse'], self.stats['source_structure_error'],
                                                     sum(photo_losses)/len(photo_losses)))
        self.stats['clean_photo_weight'] = self.distortion.clean_weight
        return self.stats['allocation_distortion'], gradients[0]+self.distortion.lambda_s*gradients[1]

    @torch.no_grad()
    def delta_components(self, scene):
        from .rendering import render
        parts = super().delta_components(branch_scene(scene))
        if torch.equal(scene[:, -1], self.keep):
            return parts
        clean = branch_scene(scene, clean=True)
        deltas = []
        for camera, (base, photo) in zip(self.cameras, self.clean_views):
            image = render(clean[:, :-1], camera, self.degree, self.white_background, existence=clean[:, -1])
            delta = image.double()-base.double()
            deltas.append((2*(base.double()-photo.double())*delta+delta.square()).mean())
        parts[0] += self.distortion.clean_weight*torch.stack(deltas).mean()
        return parts
