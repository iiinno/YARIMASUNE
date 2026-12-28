"""Engine tensor slicing, T4 WeightFile preadv slicing, and 1/64 residual scaling tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "needs torch")
class EngineAndT4Test(unittest.TestCase):
    def test_slice_moe_layer_tensors_preserves_routed_dim_and_selected_experts(self):
        from yarimasune.engine import slice_moe_layer_tensors

        routed_dim = 8
        n_experts = 16
        ffn_in = torch.arange((routed_dim + n_experts) * 4, dtype=torch.float32).reshape(routed_dim + n_experts, 4)
        router_bias = torch.arange(n_experts, dtype=torch.float32)
        keep = torch.tensor([1, 5, 11, 14])
        sliced = slice_moe_layer_tensors({"ffn_in": ffn_in, "router_bias": router_bias}, routed_dim, keep)
        self.assertEqual(sliced["ffn_in"].shape, (routed_dim + 4, 4))
        torch.testing.assert_close(sliced["ffn_in"][:routed_dim], ffn_in[:routed_dim])
        torch.testing.assert_close(sliced["ffn_in"][routed_dim:], ffn_in[routed_dim + keep])
        torch.testing.assert_close(sliced["router_bias"], router_bias[keep])

    def test_t4_weight_file_preadv_matches_safetensors_full_and_sliced(self):
        from safetensors.torch import save_file

        from yarimasune.t4 import WeightFile

        w = {
            "dense": torch.randn(12, 8, dtype=torch.float16),
            "experts": torch.arange(20 * 6, dtype=torch.uint8).reshape(20, 6),
        }
        keep = np.array([0, 1, 5, 6, 7, 19], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.safetensors"
            save_file(w, str(path))
            with WeightFile(path, "cpu") as wf:
                torch.testing.assert_close(wf.read("dense"), w["dense"])
                torch.testing.assert_close(wf.read("experts", keep=keep), w["experts"][keep])

    def test_take_supports_instructions_and_per_codebook_controls(self):
        from yarimasune import Take

        cb_cfg = (1.0, 1.35, 1.35, 1.3, 1.25, 1.25, 1.2, 1.2, 1.2, 1.2)
        cb_temp = (0.85, 0.72, 0.68, 0.62, 0.48, 0.48, 0.48, 0.48, 0.48, 0.48)
        tk = Take(text="hello", voice=None, seed=7, instructions="Dry booth.", cb_cfg=cb_cfg, cb_temp=cb_temp)
        self.assertEqual(tk.instructions, "Dry booth.")
        self.assertEqual(tk.cb_cfg, cb_cfg)
        self.assertEqual(tk.cb_temp, cb_temp)

    def test_decode_together_batches_trunk_and_synthesizes_unpadded(self):
        from yarimasune.base import decode_together

        class _FakeModel:
            def __init__(self):
                self.trunk_shapes = []
                self.synth_lengths = []

            def decode_trunk(self, x):
                self.trunk_shapes.append(tuple(x.shape))
                b, _, t = x.shape
                out = torch.zeros(b, 4, t * 2, dtype=torch.float32)
                for i in range(b):
                    out[i] = float(x[i, 0, 0])
                return out

            def synthesize(self, states):
                self.synth_lengths.append(int(states.shape[-1]))
                return states[:, 0, :]

        class _FakeDecoder:
            def __init__(self):
                self.device = "cpu"
                self.headroom_gain = 1.0
                self.model = _FakeModel()

        dec = _FakeDecoder()
        c0 = torch.full((10, 10), 1, dtype=torch.int16)
        c1 = torch.full((300, 10), 2, dtype=torch.int16)
        c2 = torch.full((20, 10), 3, dtype=torch.int16)
        waves = decode_together(dec, [c0, c1, c2], frames=512)
        self.assertEqual(dec.model.trunk_shapes, [(1, 10, 300), (2, 10, 20)])
        self.assertEqual(dec.model.synth_lengths, [600, 40, 20])
        self.assertEqual([len(w) for w in waves], [20, 600, 40])
        self.assertEqual([float(w[0]) for w in waves], [1.0, 2.0, 3.0])

    def test_make_attnres_bank_returns_cpu_bank_on_cpu(self):
        from yarimasune.kernels import AttnResBank, make_attnres_bank

        bank = make_attnres_bank(3, 2, 16, 1e-6, "cpu", torch.float32)
        self.assertIs(type(bank), AttnResBank)


if __name__ == "__main__":
    unittest.main()
