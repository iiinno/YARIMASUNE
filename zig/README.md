# YARIMASUNE (CPU and Vulkan)

Runs [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) text-to-speech on the CPU, or on a Vulkan GPU if available. It is written in Zig and GLSL only, with no PyTorch or ONNX Runtime. If you have an NVIDIA GPU, use the [PyTorch version](../python/README.md).

[日本語](README.ja.md)

Command output and code comments are in Japanese.

## Requirements

- x86-64 Linux with AVX2 and FMA
- Zig 0.17.1
- 44 GB of free disk space (40 GB of weights, plus 2 GB after conversion)
- Optional: a Vulkan 1.2 GPU. Integrated GPUs work.

Not every CPU and GPU has been tested.

## Setup

```bash
git clone https://github.com/iiinno/YARIMASUNE.git
cd YARIMASUNE/zig
zig build --release=fast
scripts/download_weights.sh
zig-out/bin/yarimasune-zig quantize
```

If `download_weights.sh` is interrupted, run it again to resume. `quantize` converts the non-expert weights to 8 bits. You need to run it only once.

## Usage

```bash
zig-out/bin/yarimasune-zig speak \
  --text "えっ、ほんとに?じゃあ、明日いっしょに行こうよ。" \
  --voice voice.safetensors \
  --out out.wav
```

`--voice` takes a safetensors file that holds embedded rows `rows` [N, 2560]. Reference WAV files cannot be passed directly. Without `--voice`, no voice is specified.

If a usable GPU is found, decoding runs on it. The LM runs on the GPU only when all the weights it needs fit there. Pass `--device cpu` to run everything on the CPU.

To speak several lines, use `--jobs`, which loads the weights only once.

```bash
cat > jobs.jsonl <<'JSON'
{"text": "おはよう。", "out": "1.wav", "seed": 1}
{"text": "もう起きてたの?", "out": "2.wav", "seed": 2}
JSON
zig-out/bin/yarimasune-zig speak --jobs jobs.jsonl --voice voice.safetensors
```

From the second run with the same voice, the voice rows are not computed again. The result stays in `~/.cache/yarimasune`, about 70 MB per voice, and is never deleted automatically.

Run `yarimasune-zig help` for the other options (in Japanese).

## Choosing between speed and accuracy

ZONOS3-Small has 47 layers with 256 experts each, and one step uses only 8 experts per layer. The expert weights total 31 GiB. By default all 256 experts are used, so a PC that cannot hold them in RAM waits for the disk.

With `--router` and a table of expert usage, only the most used experts are kept. This is faster, but the fewer you keep, the further the output moves from the original model. The `calibrate` command of the [PyTorch version](../python/README.md) makes the table.

| Setting | Runs on | LM time | Codes changed |
|---|---|---|---|
| **Default** | LM on CPU, decoder on GPU | 1 | 4.7% |
| `--dense lm_dense.safetensors` (original precision) | Same | 1.4 | 1.3% |
| `--router router.npz` (160 experts on average) | Same | 0.8 | 5.1% |
| `--router router.npz --avg-k 80` | Both on GPU | 0.6 | 12.7% |
| Reference: official formulas in bf16 | | | 6.0% |

LM time is relative to the default setting. It was measured from the second pass over the same lines. The ratios differ between PCs.

"Codes changed" compares each setting with the official formulas computed in fp32. It is the share of sampled codes that would differ given the same context and the same random numbers, averaged over 6 utterances in 2 voices. A changed code does not necessarily sound worse, but a higher number means the output is further from the original model.

The official engine also computes in bf16 on GPUs, so it drifts from fp32 in the same way. The default setting drifts less than the official bf16 computation reproduced on a CPU (6.0%). Keeping 80 experts on average drifts about twice as much.

## Checks against the official implementation

The `scripts/check_*.py` scripts compare this engine with the official PyTorch implementation in fp32.

| What | Result |
|---|---|
| Token rows (7 texts) | All identical |
| Decoded waveform, CPU | SNR 68–84 dB |
| Decoded waveform, GPU | SNR 39–69 dB |
| Reference: official decoder in bf16 | SNR 27–40 dB |
| LM logits, bf16 weights (mean KL) | 0.0001–0.0006 |
| LM logits, 8-bit weights (mean KL) | 0.0014–0.0025 |

To run them, install `scripts/requirements.txt` with pip, check out the [official repository](https://github.com/Zyphra/ZONOS3-Small), and pass its path as an argument. The version checked was `afdf4d0`.

Always include speech rows when you run `check_lm.py` (`--codes`). A few prompt rows are not enough to reveal errors that grow with the position.

## Comparison of generated speech

We generated 120 clips per setting: 30 lines, 2 voices, 2 seeds. They were compared with 120 clips made with the original precision and no pruning, using 25 metrics that cover reading accuracy, voice similarity, length, pitch, loudness and spectrum.

| Setting | Result |
|---|---|
| Default (8-bit, no pruning) | One difference: the band below 1 kHz is 0.025 dB lower |
| 160 experts on average | Clips are 0.16 s (2.6%) shorter on average. This is below the variation between seeds (0.23 s) |
| 80 experts on average | Clips are 0.25 s (4.1%) longer, with 1.8 points more silence and 0.8 dB more energy at 1–4 kHz. These exceed the variation between seeds |

A "difference" means that the 95% confidence interval excludes 0. With 25 metrics, about one would do so by chance. No setting showed a difference in reading accuracy or voice similarity.

No listening test with people has been done. These metrics cannot measure pitch accent, brief noises, or how natural the delivery sounds.

## Why the non-expert weights are not 4-bit

4-bit weights shorten a step (by 5–23% on the CPU), but the logit error (KL) grew from 0.002 to 0.02–0.14. We could not confirm that this change is inaudible, so it is not used. The expert weights are the official 4-bit (NVFP4) file, used as is.

## Development

```bash
zig build test      # unit tests
zig build shaders   # after editing src/shaders/*.comp; needs glslc
```
