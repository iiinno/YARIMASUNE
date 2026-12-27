"""Public API, CLI, router calibration I/O, and security-audit regression tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

import yarimasune
from yarimasune.calibrate import compute_nonuniform_keep, load_router_mass, save_router_mass
from yarimasune.cli import build_parser
from yarimasune.setup import fetch, read_wav, write_wav


class PublicApiTest(unittest.TestCase):
    def test_top_level_exports_are_listed(self):
        for name in ("YarimasuneEngine", "T4Engine", "Take", "Voice", "fetch", "compute_nonuniform_keep"):
            self.assertIn(name, yarimasune.__all__)
        self.assertIs(yarimasune.compute_nonuniform_keep, compute_nonuniform_keep)
        self.assertIs(yarimasune.fetch, fetch)

    def test_nonuniform_keep_respects_budget_and_bounds(self):
        rng = np.random.default_rng(0)
        mass = rng.exponential(scale=1.0, size=(47, 256))
        keep = compute_nonuniform_keep(mass, avg_k=96, min_k=16)
        self.assertEqual(len(keep), 47)
        total = sum(len(k) for k in keep)
        self.assertAlmostEqual(total / 47.0, 96.0, delta=1.0)
        for k in keep:
            self.assertGreaterEqual(len(k), 16)
            self.assertLessEqual(len(k), 256)
            self.assertTrue(np.all(k[:-1] < k[1:]))  # strictly sorted unique expert IDs

    def test_router_mass_roundtrip(self):
        mass = np.arange(47 * 256, dtype=np.float64).reshape(47, 256)
        with tempfile.TemporaryDirectory() as tmp:
            p = save_router_mass(Path(tmp) / "router.npz", mass, meta={"lang": "en"})
            loaded = load_router_mass(p)
        np.testing.assert_allclose(loaded, mass)

    def test_wav_roundtrip(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        t = torch.linspace(-0.5, 0.5, 4410, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tone.wav"
            write_wav(p, t, 44100)
            got, sr = read_wav(p)
        self.assertEqual(sr, 44100)
        self.assertEqual(len(got), len(t))
        self.assertLess(float((got - t).abs().max()), 1e-3)

    def test_cli_parser_accepts_subcommands(self):
        parser = build_parser()
        a1 = parser.parse_args(["info"])
        self.assertEqual(a1.cmd, "info")
        a2 = parser.parse_args(["speak", "hello", "-o", "out.wav", "--avg-experts", "96", "--takes", "4"])
        self.assertEqual((a2.cmd, a2.avg_experts, a2.takes), ("speak", 96, 4))
        a3 = parser.parse_args(["calibrate", "--prompts", "p.txt", "-o", "r.npz"])
        self.assertEqual(a3.cmd, "calibrate")


class SecurityAuditSelfTest(unittest.TestCase):
    def _load_audit(self):
        p = Path(__file__).resolve().parent.parent / "scripts" / "security_audit.py"
        spec = importlib.util.spec_from_file_location("security_audit", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_repo_itself_passes_audit(self):
        mod = self._load_audit()
        self.assertEqual(mod.run_audit(), [])

    def test_audit_catches_leaks_and_unsafe_patterns(self):
        mod = self._load_audit()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for req in mod.REQUIRED_FILES:
                (root / req).write_text("ok\n", encoding="utf-8")
            (root / "bad.py").write_text(
                'TOKEN = "hf_' + "A" * 30 + '"\n'
                + 'PATH = "' + "/ho" + 'me/alice/secret"\n'
                + 'subprocess.run("ls", ' + "sh" + "ell=True)\n",
                encoding="utf-8",
            )
            (root / "model.safetensors").write_bytes(b"fake")
            findings = mod.run_audit(root)
        joined = "\n".join(findings)
        self.assertIn("[secret_token]", joined)
        self.assertIn("[personal_path_or_user]", joined)
        self.assertIn("[unsafe_shell_true]", joined)
        self.assertIn("[forbidden_binary_artifact]", joined)


if __name__ == "__main__":
    unittest.main()
