"""Selection logic for ConvRot quantization (no GPU or comfy-kitchen needed)."""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    from torch import nn

    from lightdecision.models.qwen35.quantize import _select_targets


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class QuantizeSelectionTests(unittest.TestCase):
    class Block(nn.Module):
        def __init__(self, dim=8):
            super().__init__()
            self.proj = nn.Linear(dim, dim)
            self.norm = nn.LayerNorm(dim)

    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(4, 8)
            self.layers = nn.ModuleList([QuantizeSelectionTests.Block() for _ in range(3)])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = QuantizeSelectionTests.Text()
            self.visual = QuantizeSelectionTests.Block()

    def names(self, **kwargs):
        return _select_targets(list(self.Model().named_modules()), **kwargs)

    def test_all_linears_selected_by_default(self):
        names = self.names(include_vision=True, skip_first_last=False, num_layers=3)
        self.assertIn("language_model.layers.0.proj", names)
        self.assertIn("language_model.layers.2.proj", names)
        self.assertIn("visual.proj", names)
        self.assertNotIn("language_model.embed_tokens", names)

    def test_vision_and_boundary_layer_policies(self):
        names = self.names(include_vision=False, skip_first_last=True, num_layers=3)
        self.assertIn("language_model.layers.1.proj", names)
        self.assertNotIn("language_model.layers.0.proj", names)
        self.assertNotIn("language_model.layers.2.proj", names)
        self.assertNotIn("visual.proj", names)

    def test_unknown_method_rejected(self):
        from lightdecision.models.qwen35 import quantize
        with self.assertRaises(ValueError):
            quantize.quantize_backbone(self.Model(), method="int4")


if __name__ == "__main__":
    unittest.main()
