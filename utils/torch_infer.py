import numpy as np
import torch
from PIL import Image
from torchvision import transforms

RESOLUTION = 260


def compute_letterbox_box(orig_w: int, orig_h: int, output_size: int = RESOLUTION) -> tuple[int, int, int, int]:
    """
    Compute (pad_left, pad_top, new_w, new_h) for aspect-preserving letterbox resize.
    Used both during preprocessing and when un-padding GradCAM++ saliency maps.
    """
    ratio = min(output_size / orig_w, output_size / orig_h)
    new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
    pad_left = (output_size - new_w) // 2
    pad_top = (output_size - new_h) // 2
    return pad_left, pad_top, new_w, new_h


class ResizeAndPad:
    """Resize image while preserving aspect ratio and pad to square (matching training)."""

    def __init__(self, output_size: int = RESOLUTION, fill: int = 0):
        self.output_size = output_size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        pad_left, pad_top, new_w, new_h = compute_letterbox_box(w, h, self.output_size)
        resized = transforms.functional.resize(img, (new_h, new_w), antialias=True)
        canvas = Image.new("RGB", (self.output_size, self.output_size), self.fill)
        canvas.paste(resized, (pad_left, pad_top))
        return canvas


def get_inference_transform() -> transforms.Compose:
    """Return deterministic inference transform pipeline matching checkpoint training."""
    return transforms.Compose([
        ResizeAndPad(RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def predict_torch(model: torch.nn.Module, image: Image.Image, device: str) -> np.ndarray:
    """Run fast no-grad inference on a PIL RGB image and return class probabilities."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("predict_torch() received a non-PyTorch model")

    transform = get_inference_transform()
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)

    return probs.cpu().numpy().squeeze()
