"""Modality-specific loss for unsupervised T1w-SWI fusion.

    L_total = w1 * L_int + w2 * L_grad + w3 * L_ssim          (thesis Eq. 5)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from monai.losses import SSIMLoss


class IntensityLoss(nn.Module):
    """Iron-preserving intensity loss: || I_f - min(I_T1w, I_SWI) ||_1  (Eq. 2).

    mode="max" gives the maximum-intensity target used in ablation settings A3 and A4.
    blur_swi=True smooths the SWI input before the target is computed (optional,
    not part of Eq. 2).
    """

    def __init__(self, mode="min", blur_swi=False, kernel_size=5, sigma=3.0):
        super().__init__()
        if mode not in ("min", "max", "avg"):
            raise ValueError(f"Unknown intensity mode: {mode}")
        self.mode = mode
        self.blur_swi = blur_swi
        self.kernel_size = kernel_size
        self.sigma = sigma

    def forward(self, t1w, swi, fused):
        if self.blur_swi:
            swi = TF.gaussian_blur(swi, kernel_size=self.kernel_size, sigma=self.sigma)
        if self.mode == "min":
            target = torch.min(t1w, swi)
        elif self.mode == "max":
            target = torch.max(t1w, swi)
        else:
            target = (t1w + swi) / 2.0
        return F.l1_loss(fused, target)


class SobelMagnitude(nn.Module):
    """|G_x| + |G_y| with 3x3 Sobel kernels."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        ky = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]])
        self.register_buffer("kx", kx[None, None])
        self.register_buffer("ky", ky[None, None])

    def forward(self, x):
        return F.conv2d(x, self.kx, padding=1).abs() + F.conv2d(x, self.ky, padding=1).abs()


class GradientLoss(nn.Module):
    """Artifact-suppressing gradient loss (Eq. 3).

    || |grad I_f| - max(|grad I_T1w|, clip_tau(|grad I_SWI|)) ||_1

    clip_swi=False removes the clipping (ablation settings A2 and A4).
    mask_swi=True also zeroes SWI gradients near the foreground boundary (optional,
    not part of Eq. 3).
    """

    def __init__(self, clip_swi=True, tau=3.0, mask_swi=False, erosion_kernel=11):
        super().__init__()
        self.sobel = SobelMagnitude()
        self.clip_swi = clip_swi
        self.tau = tau
        self.mask_swi = mask_swi
        self.erosion_kernel = erosion_kernel

    def _eroded_foreground(self, x):
        k = self.erosion_kernel
        mask = (x > 0.0).float()
        return -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=k // 2)

    def forward(self, t1w, swi, fused):
        g_t1w, g_swi, g_fused = self.sobel(t1w), self.sobel(swi), self.sobel(fused)
        if self.mask_swi:
            g_swi = g_swi * self._eroded_foreground(swi)
        if self.clip_swi:
            g_swi = g_swi.clamp(0, self.tau)
        return F.l1_loss(g_fused, torch.max(g_t1w, g_swi))


class StructuralLoss(nn.Module):
    """alpha * (1 - SSIM(I_f, I_T1w)) + (1 - alpha) * (1 - SSIM(I_f, I_SWI))  (Eq. 4)."""

    def __init__(self, alpha=0.9):
        super().__init__()
        self.alpha = alpha
        self.ssim_loss = SSIMLoss(
            spatial_dims=2, data_range=1.0, kernel_type="gaussian", win_size=11
        )

    def forward(self, t1w, swi, fused):
        return self.alpha * self.ssim_loss(t1w, fused) + (1 - self.alpha) * self.ssim_loss(swi, fused)


class FusionLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weights = tuple(cfg.weights)
        self.intensity = IntensityLoss(**cfg.intensity)
        self.gradient = GradientLoss(**cfg.gradient)
        self.structure = StructuralLoss(cfg.ssim_alpha)

    def forward(self, t1w, swi, fused):
        w_int, w_grad, w_ssim = self.weights
        terms = {
            "loss_intensity": w_int * self.intensity(t1w, swi, fused),
            "loss_gradient": w_grad * self.gradient(t1w, swi, fused),
            "loss_ssim": w_ssim * self.structure(t1w, swi, fused),
        }
        return sum(terms.values()), terms
