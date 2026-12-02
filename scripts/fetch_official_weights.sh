#!/usr/bin/env bash
# 下载有直链的经典水印官方权重; Google Drive 那批只打印提示。
# 用法: bash scripts/fetch_official_weights.sh [目标目录]
# 默认目标: /mnt/xsj2023/PretrainedWatermarks
set -u
OUT="${1:-/mnt/xsj2023/PretrainedWatermarks}"
mkdir -p "$OUT" || exit 1
echo "→ $OUT"

fetch() {  # $1=url  $2=subdir
  local url="$1" sub="$2" name
  name="$(basename "$url")"
  mkdir -p "$OUT/$sub"
  if [ -s "$OUT/$sub/$name" ]; then echo "  跳过 $sub/$name (已存在)"; return; fi
  echo "  下载 $sub/$name"
  curl -fL --retry 2 --connect-timeout 15 "$url" -o "$OUT/$sub/$name.part" && \
    mv "$OUT/$sub/$name.part" "$OUT/$sub/$name" || echo "  [失败] $url"
}

echo "== VideoSeal (MIT) =="
fetch "https://dl.fbaipublicfiles.com/videoseal/checkpoint.pth" videoseal

echo "== TrustMark Q (MIT, S3) =="
for f in encoder_Q.ckpt decoder_Q.ckpt trustmark_Q.yaml; do
  fetch "https://cai-watermark.adobe.net/watermarking/trustmark-models/$f" trustmark
done

echo "== StegaStamp (官方 TensorFlow) =="
fetch "http://people.eecs.berkeley.edu/~tancik/stegastamp/saved_models.tar.xz" stegastamp

echo "== UDH (仅非商业学术用途) =="
echo "  UDH 权重在 Nextcloud: https://cloud.frameau.xyz/index.php/s/dFGagRWystSss7D"
echo "  需手动下载 training/ 目录到 $OUT/udh/"

echo "== Google Drive / 仓库内置 =="
cat <<'EOF'
  MBRS   https://github.com/jzyustc/MBRS          (README 内 Google Drive)
  CIN    https://drive.google.com/file/d/1wqnqhPv92mHwkEI4nMh-sI5aDgh-usr7/view
  SepMark https://github.com/sh1newu/SepMark      (README 内 "here")
  RivaGAN https://github.com/ShieldMnt/invisible-watermark (ONNX, 社区导出)
  PIMoG  https://github.com/FangHanNUS/PIMoG-...  (仓库内 models/, epoch99)
EOF
echo "完成。注意: 这些权重与 wmflow 结构不兼容, 仅供对照实验。"
