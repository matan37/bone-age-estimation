import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save)

    def _save(self, module, inp, out):
        self.activations = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "gradients", g))

    def __call__(self, x: torch.Tensor, male: torch.Tensor):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)
        out = self.model(x, male)
        out.sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        cam_min = cam.flatten(1).min(1)[0][:, None, None]
        cam_max = cam.flatten(1).max(1)[0][:, None, None]
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam.detach().cpu().numpy(), out.detach()


def overlay_cam(img: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    heat = colormaps["jet"](cam)[..., :3]
    base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    blended = (1 - alpha) * base + alpha * heat
    return Image.fromarray((blended * 255).astype(np.uint8))
