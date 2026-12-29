# YARIMASUNE(CPU・Vulkan 版)

[ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) の音声合成を CPU で動かす推論エンジンです。Vulkan の GPU があれば、それも使います。Zig と GLSL だけで書いてあり、PyTorch も ONNX Runtime も使いません。NVIDIA の GPU がある場合は、[PyTorch 版](../python/README.ja.md)を使ってください。

[English](README.md)

## 動く環境

- AVX2 と FMA を持つ x86-64 の Linux
- Zig 0.17.1
- ディスクの空き 44 GB(重み 40 GB と、変換後の 2 GB)
- Vulkan 1.2 の GPU(任意。内蔵 GPU でも使えます)

すべての CPU と GPU で動作を確認したわけではありません。

## 準備

```bash
git clone https://github.com/iiinno/YARIMASUNE.git
cd YARIMASUNE/zig
zig build --release=fast
scripts/download_weights.sh
zig-out/bin/yarimasune-zig quantize
```

`download_weights.sh` は、途中で切れてももう一度実行すれば続きから取得します。`quantize` は専門家以外の重みを 8 bit に変換します。最初に1回だけ実行してください。

## 使い方

```bash
zig-out/bin/yarimasune-zig speak \
  --text "えっ、ほんとに?じゃあ、明日いっしょに行こうよ。" \
  --voice voice.safetensors \
  --out out.wav
```

`--voice` には、埋め込み済みの行 `rows` [N, 2560] を持つ safetensors を渡します。参照音声の WAV は直接渡せません。省くと、声を指定せずに話します。

使える GPU があれば、復号は GPU で計算します。LM は、使う重みがすべて GPU に載るときだけ GPU で計算します。`--device cpu` を付けると、すべて CPU で計算します。

続けて何文も話すときは `--jobs` を使います。重みの読み込みが1回で済みます。

```bash
cat > jobs.jsonl <<'JSON'
{"text": "おはよう。", "out": "1.wav", "seed": 1}
{"text": "もう起きてたの?", "out": "2.wav", "seed": 2}
JSON
zig-out/bin/yarimasune-zig speak --jobs jobs.jsonl --voice voice.safetensors
```

同じ声で2回目に話すときは、声の部分の計算を省きます。計算結果は `~/.cache/yarimasune` に1つ約 70 MB で残り、自動では消えません。

ほかの引数は `yarimasune-zig help` で確かめられます。

## 速さと精度の選び方

ZONOS3-Small は、47 の層がそれぞれ 256 個の専門家を持ち、1回の計算で1層につき8個だけを使います。専門家の重みは合わせて 31 GiB あります。既定では256個すべてを使うので、メモリに載りきらない PC ではディスクの読み込みを待ちます。

`--router` に使用頻度の表を渡すと、よく使う専門家だけを残します。速くなりますが、残す数を減らすほど元のモデルからずれます。表は [PyTorch 版](../python/README.ja.md)の `calibrate` で作ります。

| 設定 | 計算する場所 | LM の時間 | 符号が変わる率 |
|---|---|---|---|
| **既定** | LM は CPU、復号は GPU | 1 | 4.7% |
| `--dense lm_dense.safetensors`(元の精度) | 同上 | 1.4 | 1.3% |
| `--router router.npz`(平均160個) | 同上 | 0.8 | 5.1% |
| `--router router.npz --avg-k 80` | どちらも GPU | 0.6 | 12.7% |
| 参考: 公式の計算を bf16 で行ったもの | | | 6.0% |

「LM の時間」は、既定の設定を1としたときの比です。同じ文を続けて話したときの、2周目以降の時間で比べています。比は PC によって変わります。

「符号が変わる率」は、公式の計算式を fp32 で行った結果と比べた値です。同じ文脈と同じ乱数で引いたときに、選ばれる符号が別のものになる割合を表します。6本の音声(声2種類)の平均です。符号が変わっても音が悪くなるとは限りませんが、大きいほど元のモデルから離れています。

公式のエンジンも GPU では bf16 で計算するので、fp32 から同じようにずれます。既定の設定のずれは CPU で再現した公式の bf16 のずれ(6.0%)より小さい値でした。平均80個まで減らすと、その約2倍になります。

## 公式の計算との照合

`scripts/` の `check_*.py` が公式の PyTorch 実装(fp32)と比べます。

| 対象 | 結果 |
|---|---|
| トークン列(7文) | すべて一致 |
| 復号した波形、CPU | SNR 68〜84 dB |
| 復号した波形、GPU | SNR 39〜69 dB |
| 参考: 公式の復号を bf16 で行ったもの | SNR 27〜40 dB |
| LM のロジット、bf16 の重み(KL の平均) | 0.0001〜0.0006 |
| LM のロジット、8 bit の重み(同上) | 0.0014〜0.0025 |

試すには `pip install -r scripts/requirements.txt` を実行し、[公式のリポジトリ](https://github.com/Zyphra/ZONOS3-Small)を checkout して、そのパスを引数に渡します。照合したコミットは `afdf4d0` です。

`check_lm.py` は、音声の行を必ず含めて実行してください(`--codes`)。プロンプトの数行だけでは、行が進むほど大きくなる誤りを見逃します。

## 音声での比較

30文を2つの声と2つの乱数で読ませ、設定ごとに120本を作りました。元の精度で枝刈りをしない120本と、読みの正確さ、声の近さ、長さ、高さ、音量、周波数の偏りなど25の指標で比べています。

| 設定 | 結果 |
|---|---|
| 既定(8 bit、枝刈りなし) | 差が見えたのは1つだけで、1 kHz 以下の帯域が 0.025 dB 小さい |
| 平均160個 | 音声が平均 0.16 秒(2.6%)短い。乱数を変えたときの揺れ(0.23 秒)より小さい |
| 平均80個 | 音声が 0.25 秒(4.1%)長く、無音が 1.8 ポイント多く、1〜4 kHz が 0.8 dB 大きい。乱数を変えたときの揺れを超える |

「差が見えた」は、差の 95% 信頼区間が 0 を含まないことを指します。25個も比べれば、差がなくても1つほどは外れます。読みの正確さと声の近さには、どの設定でも差が見えませんでした。

人が聞き比べる試験はしていません。アクセント、一瞬のノイズ、話し方の自然さは、この指標では測れません。

## 専門家以外の重みを 4 bit にしない理由

4 bit にすると1回の計算は短くなりますが(CPU で 5〜23% 短縮)、ロジットのずれ(KL)が 0.002 から 0.02〜0.14 に増えました。聞いて分からない変化だと確かめられなかったので、採用していません。専門家の重みは、公式が 4 bit(NVFP4)で配っているファイルをそのまま使います。

## 開発

```bash
zig build test      # 単体テスト
zig build shaders   # src/shaders/*.comp を書き換えたとき。glslc が要ります
```
