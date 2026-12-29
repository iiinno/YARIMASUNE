"""Kernel correctness, negative-zero guard, AttnResBank, and Triton sm_75/sm_89 compile checks."""

from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None

try:
    import triton
except ImportError:
    triton = None


@unittest.skipUnless(torch is not None, "needs torch")
class KernelCpuTest(unittest.TestCase):
    def test_refuse_negative_zeros_detects_code_8_in_either_nibble(self):
        from yarimasune.kernels import refuse_negative_zeros

        clean = {"w13.packed": torch.zeros(4, 16, 8, dtype=torch.uint8), "w2.packed": torch.zeros(4, 8, 8, dtype=torch.uint8)}
        refuse_negative_zeros(clean)

        bad_lo = {**clean, "w13.packed": torch.full((4, 16, 8), 0x08, dtype=torch.uint8)}
        with self.assertRaises(ValueError):
            refuse_negative_zeros(bad_lo)

        bad_hi = {**clean, "w2.packed": torch.full((4, 8, 8), 0x80, dtype=torch.uint8)}
        with self.assertRaises(ValueError):
            refuse_negative_zeros(bad_hi)

    def test_attn_res_bank_matches_exact_rms_softmax_mix(self):
        from torch.nn import functional as F
        from yarimasune.kernels import AttnResBank

        torch.manual_seed(0)
        blocks, rows, dim = 3, 4, 32
        eps = 1e-6
        bank = AttnResBank(blocks, rows, dim, eps, torch.device("cpu"), torch.float32)
        q = torch.randn(dim)
        w = torch.randn(dim)
        history = []
        partial = torch.randn(rows, dim)
        for _ in range(2):
            bank.push(partial.clone())
            history.append(partial.clone())
            partial = partial + torch.randn(rows, dim)
            stack = torch.stack([*history, partial], dim=0)
            normed = F.rms_norm(stack, (dim,), eps=eps)
            alpha = (normed * q).sum(-1).softmax(0)
            expected = (stack * alpha.unsqueeze(-1)).sum(0)
            torch.testing.assert_close(bank.mix(partial, q), expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(bank.mix_normed(partial, q, w), F.rms_norm(expected, (dim,), w, eps=eps), atol=1e-5, rtol=1e-5)

    def test_gdn_update_torch_shapes_and_finiteness(self):
        from yarimasune.kernels import gdn_update_torch

        torch.manual_seed(1)
        bsz, heads, hd = 2, 4, 16
        value = heads * hd
        inner = value // 2
        conv_dim = 2 * inner + value
        mixed = torch.randn(bsz, conv_dim + value + 2 * heads)
        w = {
            "conv": torch.randn(conv_dim, 4),
            "A_log": torch.zeros(heads),
            "dt_bias": torch.zeros(heads),
            "out_weight": torch.ones(hd),
        }
        state = torch.zeros(bsz, heads, hd, hd, dtype=torch.float32)
        tail = torch.zeros(bsz, 3, conv_dim, dtype=torch.float32)
        out = gdn_update_torch(mixed, w, state, tail)
        self.assertEqual(out.shape, (bsz, value))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(state).all())

    def test_default_experts_falls_back_cleanly_on_cpu(self):
        from yarimasune.kernels import default_experts

        fn = default_experts("cpu")
        self.assertTrue(callable(fn))


@unittest.skipUnless(torch is not None and triton is not None, "needs torch and triton")
class KernelCompileTest(unittest.TestCase):
    def test_nvfp4_and_gdn_triton_kernels_compile_for_sm75_and_sm89(self):
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile as triton_compile

        from yarimasune import kernels as yk

        for arch, fn, sig, consts in [
            (
                89,
                yk._grouped_mv,
                {
                    "X": "*bf16", "PAIR": "*i64", "START": "*i64",
                    "W": "*u8", "S": "*u8", "G": "*fp32", "SCALE": "*fp32", "Y": "*bf16",
                },
                {"M": 512, "K": 640, "FAN": 8, "GLU": True, "N": yk.PAIRS, "R": yk.ROWS, "C": yk.COLUMNS, "DT": yk.tl.bfloat16},
            ),
            (
                75,
                yk._dp4a_mv,
                {
                    "X": "*i32", "XS": "*fp32", "PAIR": "*i64", "START": "*i64",
                    "W": "*i32", "S": "*u8", "G": "*fp32", "SCALE": "*fp32",
                    "Y": "*i8", "YS": "*fp32",
                },
                {"M": 512, "K": 640, "FAN": 8, "GLU": True, "N": yk.PAIRS_T4, "R": yk.ROWS, "C": yk.COLUMNS, "DT": yk.tl.float16},
            ),
        ]:
            src = ASTSource(fn=fn, signature=sig, constexprs=consts)
            compiled = triton_compile(src, target=GPUTarget("cuda", arch, 32))
            self.assertIn("ptx", compiled.asm)
            self.assertGreater(len(compiled.asm["ptx"]), 100)


if __name__ == "__main__":
    unittest.main()
