# Security Policy

Report vulnerabilities through "Report a vulnerability" in the Security tab, not in a public issue.

Only load files you trust. The Zig engine parses safetensors, npy, npz and JSON files in native code, and the scripts that compare it with the official implementation run Python code from the checkout you pass to them.
