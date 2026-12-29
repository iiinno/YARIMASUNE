# YARIMASUNE

Fast inference engines for the text-to-speech model [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small).

[日本語](README.ja.md)

| Engine | Use it when | Built with |
|---|---|---|
| [`python/`](python/README.md) | You have an NVIDIA GPU (2× T4, L4, RTX 24 GB, A100) | PyTorch, Triton |
| [`zig/`](zig/README.md) | You do not have an NVIDIA GPU. Runs on the CPU, and on a Vulkan GPU if available | Zig, GLSL |

The two engines are independent. Installation and usage are described in each directory.

## License

[Apache License 2.0](LICENSE). The model and its official implementation are by [Zyphra](https://github.com/Zyphra/ZONOS3-Small) (Apache-2.0).
