# YARIMASUNE

音声合成モデル [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) を速く動かす推論エンジンです。

[English](README.md)

| エンジン | 使う場面 | 使っているもの |
|---|---|---|
| [`python/`](python/README.ja.md) | NVIDIA の GPU がある(T4 ×2、L4、RTX 24 GB、A100) | PyTorch、Triton |
| [`zig/`](zig/README.ja.md) | NVIDIA の GPU がない。CPU で動き、Vulkan の GPU があれば使う | Zig、GLSL |

2つのエンジンは独立しています。入れ方と使い方は、それぞれのフォルダの README にあります。

## ライセンス

[Apache License 2.0](LICENSE) です。モデルと公式実装は [Zyphra](https://github.com/Zyphra/ZONOS3-Small) のものです(Apache-2.0)。
