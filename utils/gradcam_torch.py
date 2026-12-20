"""
Single-pass GradCAM++ implementation for PyTorch EfficientNet-B2 models with
aspect-ratio unpadding (removing ResizeAndPad letterbox bars before image overlay)
and guaranteed forward/backward hook cleanup.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .torch_infer import RESOLUTION, compute_letterbox_box, get_inference_transform


class GradCAMPlusPlus:
    """GradCAM++ hooking into the final convolutional block of SimpleClassifier.encoder."""

    def __init__(self, model: torch.nn.Module, target_layer=None):
        self.model = model
        self.model.eval()
        self.target_layer = model.encoder[-1] if target_layer is None else target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, inp, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

    def remove_hooks(self) -> None:
        if getattr(self, "_fwd_handle", None) is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None
        if getattr(self, "_bwd_handle", None) is not None:
            self._bwd_handle.remove()
            self._bwd_handle = None

    def forward_and_cam(self, input_tensor: torch.Tensor, target_class: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Execute a SINGLE forward + backward pass returning both softmax probabilities
        and the [0, 1] GradCAM++ spatial saliency map.
        """
        input_tensor = input_tensor.requires_grad_(True)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy().squeeze()

        if target_class is None:
            target_class = int(np.argmax(probs))

        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1.0
        logits.backward(gradient=one_hot, retain_graph=False)

        gradients = self.gradients
        activations = self.activations

        grad_2 = gradients ** 2
        grad_3 = grad_2 * gradients
        sum_activations = activations.sum(dim=(2, 3), keepdim=True)
        alpha_denom = 2.0 * grad_2 + sum_activations * grad_3
        alpha_denom = torch.where(alpha_denom != 0, alpha_denom, torch.ones_like(alpha_denom))
        alpha = grad_2 / alpha_denom

        weights = (alpha * F.relu(gradients)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))

        cam_np = cam.squeeze().cpu().numpy()
        cam_np = cam_np - cam_np.min()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()
        return probs, cam_np

    def generate(self, input_tensor: torch.Tensor, target_class: int | None = None) -> np.ndarray:
        _, cam_np = self.forward_and_cam(input_tensor, target_class=target_class)
        return cam_np


def _unpad_and_resize_cam(cam_square: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
    """
    Upsample CAM to RESOLUTION x RESOLUTION, crop out letterbox padding added by ResizeAndPad,
    and resize cleanly to (orig_w, orig_h) so saliency aligns accurately with non-square lesions.
    """
    cam_sq = cv2.resize(cam_square.astype(np.float32), (RESOLUTION, RESOLUTION), interpolation=cv2.INTER_CUBIC)
    cam_sq = np.clip(cam_sq, 0.0, 1.0)
    pad_left, pad_top, new_w, new_h = compute_letterbox_box(orig_w, orig_h, RESOLUTION)
    cropped = cam_sq[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
    if cropped.size == 0:
        cropped = cam_sq
    resized = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    resized = resized - resized.min()
    if resized.max() > 0:
        resized = resized / resized.max()
    return resized


def apply_colormap(heatmap: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap, 0.0, 1.0))
    colored = cv2.applyColorMap(heatmap_uint8, colormap)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def render_cam_images(original_image: Image.Image, cam_square: np.ndarray, alpha: float = 0.4) -> tuple[Image.Image, Image.Image]:
    orig_w, orig_h = original_image.size
    aligned_cam = _unpad_and_resize_cam(cam_square, orig_w, orig_h)
    heatmap_rgb = apply_colormap(aligned_cam)
    img_array = np.array(original_image.convert("RGB"))
    overlay = np.clip((1.0 - alpha) * img_array + alpha * heatmap_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(heatmap_rgb), Image.fromarray(overlay)


def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class: int | None = None,
) -> tuple[Image.Image, Image.Image]:
    gradcam = GradCAMPlusPlus(model)
    try:
        cam_sq = gradcam.generate(input_tensor, target_class=target_class)
    finally:
        gradcam.remove_hooks()
    return render_cam_images(original_image, cam_sq)


def predict_and_explain(
    model: torch.nn.Module,
    image: Image.Image,
    device: str,
    enable_gradcam: bool = True,
    target_class: int | None = None,
) -> tuple[np.ndarray, Image.Image | None, Image.Image | None]:
    """
    Unified single-pass prediction + optional GradCAM++ explanation (eliminates double forward passes).
    """
    transform = get_inference_transform()
    x = transform(image).unsqueeze(0).to(device)

    if not enable_gradcam:
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).cpu().numpy().squeeze()
        return probs, None, None

    gradcam = GradCAMPlusPlus(model)
    try:
        probs, cam_sq = gradcam.forward_and_cam(x, target_class=target_class)
    finally:
        gradcam.remove_hooks()

    heatmap_img, overlay_img = render_cam_images(image, cam_sq)
    return probs, heatmap_img, overlay_img
