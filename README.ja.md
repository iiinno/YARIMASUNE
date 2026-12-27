# YARIMASUNE

**[`Zyphra/ZONOS3-Small`](https://huggingface.co/Zyphra/ZONOS3-Small) をコンシューマ GPU・無料クラウド GPU（Tesla T4 ×2 15 GB / L4 22 GB / RTX 24 GB / A100）で超高速に動かす NVFP4 推論エンジンです。**

[English README is here (README.md)](README.md)

> **エンジン単体公開:** 本リポジトリは Apache-2.0 の推論エンジン本体とキャリブレーション用ツールのみを公開します。剪定・改造済みモデル重みや話者データセットは含まれません。重みは公式 `Zyphra/ZONOS3-Small`（Apache-2.0）から直接取得します。

---

## 主な特徴

公式エンジンは H100 専用（`sm_90a`, `flash-attn-4`, VRAM 40〜73 GiB）ですが、YARIMASUNE は PyTorch と自前 Triton カーネルのみで **Turing (`sm_75`)・Ampere (`sm_80`/`sm_86`)・Ada (`sm_89`)・Hopper (`sm_90`)** 上で動作します（外部カーネルリポジトリ依存なし）。

- **自前 Triton NVFP4 MoE カーネル** (`src/yarimasune/kernels.py`)
  - `grouped_experts`: 同じ expert を選んだ複数行をまとめて 1 回だけ重み読み込み（`sm_80+` bf16/fp16）。
  - `dp4a_grouped_experts` / `block_experts`: `sm_75`（T4）向けに NVFP4 を PTX `prmt`＋厳密 `int8` `dp4a` で演算。
- **T4×2 専用 24+24 層パイプライン（`T4Engine`）**
  - 48 層を `AttnResBank` のブロック境界で 2 枚の 15 GiB T4 へ分割。
  - FP16 残差オーバーフロー（最大約 95,636 > FP16 上限 65,504）を厳密な `1/64` スケーリング（`DIVIDE = 64`）で解消し、行列積を FP16 Tensor Core で高速化。
  - 2 レーン・マイクロバッチ重ね実行＋GPU 別 CUDA Graph＋空きスロット再利用。
- **不均一 MoE エキスパート剪定（`compute_nonuniform_keep`）**
  - 利用者がオープン音声で計測した `router.npz` から、各層のルーター確率質量を最大化するように保持エキスパート数を自動配分（22〜24 GB GPU 向け `avg_k=96`、T4×2 向け `avg_k=144` 等）。
- **Codebook 分離 CFG・温度制御**
  - ZAC-1 の 10 コードブックごとに異なる CFG (`cb_cfg`)・温度 (`cb_temp`) を設定可能。

---

## 実測ベンチマーク

以下はすべて実機での実測値です。

### Tesla T4 ×2（`14.56 GiB × 2`, `sm_75`, 不均一平均 144 experts/層）

| 項目 | 実測値 | 備考 |
|---|---:|---|
| 32 テイク（音声 181.9 秒） | **16.53 秒（RTF 0.0909 / 実時間の 11 倍速）** | 3 回中央値、`dp4a`＋2 レーン CUDA Graph |
| 64 テイク（音声 365.8 秒） | **30.17 秒（RTF 0.0825 / 実時間の 12 倍速）** | 空きスロット再利用 |
| held-out ΔCE（`fp16_dp4a − bf16_mv`） | **−0.00323** | bf16 参照比で劣化なし |
| Peak VRAM（32 テイク） | **12.81 + 12.50 GiB** | 14.56 GiB × 2 に収容 |
| 途中停止テイク | **0 / 64** | 全 64 本正常終了 |

### T4 単体（`sm_75`）MoE カーネル比較（47 層合計・`b=12`）

| カーネル | 47 層合計時間 | 高速化倍率 | 実効帯域 |
|---|---:|---:|---:|
| 行ごと bf16/fp16 ベースライン | 386.37 ms | 1.00× | 32.3 GB/s |
| **YARIMASUNE `dp4a_grouped_experts`** | **44.23 ms** | **8.74×** | **120.5 GB/s** |

---

## インストールと使い方

```bash
git clone https://github.com/<your-org>/YARIMASUNE.git
cd YARIMASUNE
pip install -e ".[gpu]"

# 検出 GPU と推奨バックエンドを確認
yarimasune info

# 任意のオープン文章から router.npz を作成（16〜24 GB GPU 向け剪定時）
yarimasune calibrate --prompts open_prompts.txt -o router.npz

# 音声生成
yarimasune speak "こんにちは、YARIMASUNEエンジンです。" -o out.wav --router router.npz --avg-experts 96
```

## テストとセキュリティ検査

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 scripts/security_audit.py
```

## ライセンス

- **Apache License 2.0**（[LICENSE](LICENSE)）
- モデル本体・トークナイザ・公式プロンプトビルダーは `Zyphra/ZONOS3-Small`（Apache-2.0）に準拠します。
