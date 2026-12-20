import glob
import os
import unittest
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import efficientnet_b2

from utils.gradcam_torch import predict_and_explain
from utils.model_registry import get_available_models, load_benchmark_metrics, load_classes
from utils.torch_infer import RESOLUTION, ResizeAndPad, compute_letterbox_box
from utils.torch_model import SimpleClassifier, load_torch_model

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestSkinClassifierSuite(unittest.TestCase):
    def test_registry_and_audited_benchmark_json(self):
        classes = load_classes()
        self.assertEqual(len(classes), 8)
        models = get_available_models()
        self.assertEqual(len(models), 3)
        bench = load_benchmark_metrics()
        self.assertEqual(bench["total_images"], 1416)
        ens = bench["models"]["3-Model Ensemble Consensus"]
        self.assertGreater(ens["accuracy"], 0.97)
        self.assertGreater(ens["macro_f1"], 0.94)

    def test_curated_balanced_80_image_gallery(self):
        sample_root = os.path.join(REPO_ROOT, "sample_data", "test")
        for cls in load_classes():
            imgs = glob.glob(os.path.join(sample_root, cls.lower(), "*.jpg"))
            self.assertEqual(len(imgs), 10, f"Expected 10 curated samples for {cls}")

    def test_letterbox_resize_and_single_pass_gradcam_hook_cleanup(self):
        pad_l, pad_t, nw, nh = compute_letterbox_box(600, 450, RESOLUTION)
        self.assertEqual(nw, 260)
        self.assertEqual(nh, 195)
        self.assertEqual(pad_l, 0)
        self.assertGreater(pad_t, 0)

        img = Image.fromarray(np.random.randint(0, 255, (450, 600, 3), dtype=np.uint8))
        squared = ResizeAndPad(RESOLUTION)(img)
        self.assertEqual(squared.size, (RESOLUTION, RESOLUTION))

        backbone = efficientnet_b2(weights=None)
        model = SimpleClassifier(nn.Sequential(*backbone.features), num_classes=8)
        model.eval()

        probs, hm, ov = predict_and_explain(model, img, "cpu", enable_gradcam=True)
        self.assertEqual(probs.shape, (8,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        self.assertEqual(hm.size, (600, 450))
        self.assertEqual(ov.size, (600, 450))
        # Verify zero leaked hooks on cached encoder layer
        self.assertEqual(len(model.encoder[-1]._forward_hooks), 0)
        self.assertEqual(len(model.encoder[-1]._backward_hooks), 0)

    def test_real_checkpoint_inference_when_lfs_weights_present(self):
        models = get_available_models()
        first_cfg = next(iter(models.values()))
        if os.path.exists(first_cfg["path"]) and os.path.getsize(first_cfg["path"]) > 1_000_000:
            loaded = load_torch_model(first_cfg["path"], 8, "cpu")
            sample_img_path = sorted(glob.glob(os.path.join(REPO_ROOT, "sample_data", "test", "mel", "*.jpg")))[0]
            img = Image.open(sample_img_path).convert("RGB")
            probs, _, ov = predict_and_explain(loaded, img, "cpu", enable_gradcam=True)
            self.assertEqual(probs.shape, (8,))
            self.assertIsNotNone(ov)


if __name__ == "__main__":
    unittest.main()
