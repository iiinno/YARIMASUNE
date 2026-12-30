# YARIMASUNE

音声合成モデル [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) 向けの高速推論エンジンです。H100（VRAM 40〜73 GiB）を前提とする公式実装に対し、手元の GPU・無料クラウド GPU・CPU・Vulkan GPU で同じ 61B MoE（アクティブ 3.9B / 44.1 kHz）モデルを動かせます。

[English](README.md)

## 何ができるか

用途の異なる 2 つの独立したエンジンを収録しています。手元の環境に合わせて選んでください。

| エンジン | 対象環境 | 使用技術 | 主な特徴 |
|---|---|---|---|
| [`python/`](python/README.ja.md) | NVIDIA GPU（Tesla T4 ×2 / L4 / RTX 24 GB / A100） | PyTorch / Triton | 自前 NVFP4 MoE カーネル（`sm_75` 向け `dp4a`）、T4 ×2 の 24+24 層パイプライン、不均一エキスパート剪定 |
| [`zig/`](zig/README.ja.md) | x86-64 Linux の CPU（AVX2 + FMA）と任意の Vulkan 1.2 GPU | Zig / GLSL | PyTorch・ONNX Runtime 不要。専門家以外の重みを 8 bit 化し、声の計算結果をキャッシュ |

## 導入方法

### NVIDIA GPU 版（`python/`）

Python 3.10 以上・PyTorch 2.5 以上・Triton 3.2 以上と、CUDA GPU（`sm_75` 以降）が必要です。

```bash
git clone https://github.com/iiinno/YARIMASUNE.git
cd YARIMASUNE/python
pip install -e ".[gpu]"
yarimasune info
```

### CPU・Vulkan 版（`zig/`）

AVX2 と FMA を持つ x86-64 Linux、Zig 0.17.1、ディスク空き容量 44 GB が必要です。

```bash
git clone https://github.com/iiinno/YARIMASUNE.git
cd YARIMASUNE/zig
zig build --release=fast
scripts/download_weights.sh
zig-out/bin/yarimasune-zig quantize
```

## 使用方法

オプションや剪定テーブル（`router.npz`）の作成手順は各フォルダの README にまとめています。

- NVIDIA GPU 版: [`python/README.ja.md`](python/README.ja.md)
- CPU・Vulkan 版: [`zig/README.ja.md`](zig/README.ja.md)

## 実測ハイライト

実機での計測値です（条件と詳細は各 README の表を参照）。

- **Tesla T4 ×2（`14.56 GiB × 2` / `sm_75` / 不均一平均 144 experts/層）**: 32 テイク（音声 181.9 秒）を **16.53 秒**（RTF 0.0909 / 実時間の 11 倍速）、64 テイク（音声 365.8 秒）を **30.17 秒**（RTF 0.0825 / 実時間の 12 倍速）で生成。Peak VRAM は 12.81 + 12.50 GiB。
- **T4 単体 MoE カーネル（47 層合計 / `b=12`）**: `dp4a_grouped_experts` は **44.23 ms**（ベースライン 386.37 ms 比で **8.74 倍速**、実効帯域 120.5 GB/s）。
- **Zig / Vulkan 版と公式 fp32 の照合**: 7 文のトークン列がすべて一致。復号波形の SNR は CPU が **68〜84 dB**、GPU が **39〜69 dB**（参考: 公式復号 bf16 は 27〜40 dB）。

## ライセンス

[Apache License 2.0](LICENSE) です。モデルと公式実装は [Zyphra](https://github.com/Zyphra/ZONOS3-Small) が公開しています（Apache-2.0）。
