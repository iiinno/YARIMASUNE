#!/usr/bin/env bash
# ZONOS3-Small の推論用の重みを、分割して並列に取得する。途中で切れても、もう一度実行すれば続きから落とす。
# 使い方: scripts/download_weights.sh [保存先]
set -euo pipefail
dir="${1:-$HOME/.local/share/yarimasune/ZONOS3-Small}"
base="https://huggingface.co/Zyphra/ZONOS3-Small/resolve/39209811e793187767dc8cd633aee2314c5b44ae/zonos3"
segment=$((2 * 1024 * 1024 * 1024))
connections=6
mkdir -p "$dir"

# 1区間を取得する。引数: ファイル名 開始 終了(含む)
fetch() {
    local out="$dir/$1.seg$2" want=$(($3 - $2 + 1)) have=0
    for _ in 1 2 3 4 5 6 7 8; do
        [ -e "$out" ] && have=$(stat -c %s "$out")
        [ "$have" -ge "$want" ] && break
        curl -fL -sS -r "$(($2 + have))-$3" "$base/$1" >>"$out" || sleep 3
    done
    [ "$(stat -c %s "$out")" -eq "$want" ] || { echo "$1: $2 からの区間の大きさが合わない" >&2; return 1; }
}
export -f fetch
export dir base

# 名前と大きさ(配布元の一覧の値)
files="config.json 4400
manifest.json 1357
tokenizer.json 3036237
codec_decoder.safetensors 2068482408
lm_dense.safetensors 3968405376
refcomp.safetensors 565619552
wave_encoder.safetensors 434546944
lm_experts_nvfp4.safetensors 33266197248"

while read -r name size; do
    [ -e "$dir/$name" ] && continue
    for ((at = 0; at < size; at += segment)); do
        end=$((at + segment - 1))
        echo "$name $at $((end < size ? end : size - 1))"
    done
done <<<"$files" | xargs -r -P "$connections" -L 1 bash -c 'fetch "$@"' _

while read -r name size; do
    [ -e "$dir/$name" ] && continue
    for ((at = 0; at < size; at += segment)); do
        cat "$dir/$name.seg$at" >>"$dir/$name.part"
        rm "$dir/$name.seg$at"
    done
    [ "$(stat -c %s "$dir/$name.part")" -eq "$size" ] || { echo "$name: 大きさが合わない" >&2; exit 1; }
    mv "$dir/$name.part" "$dir/$name"
done <<<"$files"
echo "完了: $dir"
