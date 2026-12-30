"""同一份收包分开计算保留点传输损失与完整场景覆盖损失。"""
import torch


def retained_source(scene, layouts, device):
    # scene.raw 已按 Morton 顺序排列，group_ids 中的数值属于原 PLY 行号，只读有效掩码。
    keep = torch.cat([q.cpu()[ids.cpu() >= 0] > 0
                      for ids, q in zip(scene.group_ids, layouts, strict=True)])
    if len(keep) != len(scene.raw) or not keep.any():
        raise ValueError('保留集合与原场景不匹配')
    return scene.raw[keep].detach().to(device)


class KeptReference:
    """布局每步改变。在显存中保留这一份点云，每个相机只用一次。"""

    def __init__(self, raw, scene):
        self.raw, self.scene = raw, scene

    @torch.no_grad()
    def get(self, camera, device):
        from .rendering import render
        return render(self.raw, camera, self.scene.degree, self.scene.white_background)


class SeparateTargets:
    def __init__(self, transport, coverage):
        self.transport, self.coverage = transport, coverage
        self.stats = {}

    def backward_scene(self, scene):
        # 在整场反传的边界分开两个 VJP，编码器重放时覆盖预测的输入已经 detach。
        left, right = [part.detach().requires_grad_() for part in scene.chunk(2, -1)]
        loss = self.transport.backward_scene(left)
        coverage = self.coverage.backward_scene(right)
        scene.grad = torch.cat((left.grad, right.grad), -1)
        self.stats.update(self.transport.stats)
        self.stats.update(transport_render=float(loss), coverage_render=float(coverage),
                          full_after_mse=self.coverage.stats['image_mse'])
        return loss + coverage


def paired_task(scene, layouts, cameras, settings, device):
    from .prefix_feedback import image_task
    kept = retained_source(scene, layouts, device)
    transport = image_task(scene, cameras, settings, device)
    transport.reference = KeptReference(kept, scene)
    coverage = image_task(scene, cameras, settings, device)
    task = SeparateTargets(transport, coverage)
    before = []

    @torch.no_grad()
    def observe(index, image, raw):
        target = scene.reference.get(cameras[index], device)
        before.append((image - target).square().mean())
        if index + 1 == len(cameras):
            task.stats['full_before_mse'] = float(torch.stack(before).mean())

    transport.image_probe = observe
    return task
