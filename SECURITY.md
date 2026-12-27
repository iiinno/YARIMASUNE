# Security Policy

## Scope

YARIMASUNE is an inference engine for the open-source `Zyphra/ZONOS3-Small` model (Apache-2.0).
This repository distributes **engine source code only**. It does not distribute model checkpoints,
pruned weights, router calibration tables, or voice recordings.

## Reporting a Vulnerability

If you discover a security issue (such as unsafe deserialization, arbitrary command execution,
path traversal, or unintended data leakage in CLI/loading paths), please open a private
security advisory on GitHub rather than a public issue.

## Security Practices in This Repository

- **Pinned upstream revisions**: `yarimasune.setup.fetch()` pins exact Git commit SHAs and Hugging Face revisions for `Zyphra/ZONOS3-Small`.
- **No `pickle` / `torch.load` for model weights**: Model weights are loaded strictly via `safetensors` or bounded raw `preadv` reads of safetensors headers.
- **No external kernel repos**: All NVFP4 / GDN / AttnRes Triton kernels are self-contained inside `src/yarimasune/kernels.py`.
- **Automated audit**: Run `python3 scripts/security_audit.py` before every release or PR to verify zero leaked credentials, personal paths, or unsafe patterns.
