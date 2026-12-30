#!/usr/bin/env bash
# Download the SAM 3 weights and COCO train2014, resumable and verified.
#   scripts/download_data.sh             everything
#   scripts/download_data.sh sam3        sam3.pt, 3.5 GB (enough to segment your own images)
#   scripts/download_data.sh coco        train2014 images, 13.5 GB, and annotations, 0.25 GB
#   scripts/download_data.sh --check     compare the servers' sizes with the expected ones; no download
# Targets: $SAM3_CKPT and $DATA_ROOT/coco. If ML_ROOT is not set, scripts/env.sh provides it.
# An interrupted run continues where it stopped, and finished files are skipped.
# RefCOCO/+/g and Ref-L4 are fetched from Hugging Face by `python -m spatial_sam3.data.prepare`.
set -euo pipefail
if [[ -z "${ML_ROOT:-}" ]]; then
  source "$(cd "$(dirname "$0")" && pwd)/env.sh"
fi
DATA_ROOT="${DATA_ROOT:-$ML_ROOT/data}"
SAM3_CKPT="${SAM3_CKPT:-$ML_ROOT/ckpt/sam3/sam3.pt}"
coco="$DATA_ROOT/coco"

# Mirror of the gated facebook/sam3 on Hugging Face; the sha256 is that of the original file.
SAM3_URL=https://modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt
SAM3_SIZE=3450062241
SAM3_SHA256=9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
IMAGES_URL=http://images.cocodataset.org/zips/train2014.zip
IMAGES_SIZE=13510573713
IMAGES_COUNT=82783
ANNOTATIONS_URL=http://images.cocodataset.org/annotations/annotations_trainval2014.zip
ANNOTATIONS_SIZE=252872794
INSTANCES_SHA256=777ef504abfeba349930485bb32ecd5b6529129a3e010f7852e1437cb049b732

die() { echo "error: $*" >&2; exit 1; }
file_size() { if [[ -f "$1" ]]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }
sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

# fetch URL FILE SIZE: download FILE, continuing a partial one, and check its size.
fetch() {
  local url="$1" file="$2" size="$3"
  mkdir -p "$(dirname "$file")"
  if [[ "$(file_size "$file")" -lt "$size" ]]; then
    echo "downloading $url -> $file"
    curl -fL --retry 5 --retry-delay 5 -C - -o "$file" "$url"
  fi
  [[ "$(file_size "$file")" -eq "$size" ]] || die "$file has $(file_size "$file") bytes, expected $size; delete it and rerun"
}

get_sam3() {
  if [[ ! -f "$SAM3_CKPT" ]]; then
    fetch "$SAM3_URL" "$SAM3_CKPT.part" "$SAM3_SIZE"
    [[ "$(sha256 "$SAM3_CKPT.part")" == "$SAM3_SHA256" ]] || die "$SAM3_CKPT.part: wrong sha256; delete it and rerun"
    mv "$SAM3_CKPT.part" "$SAM3_CKPT"
  fi
  [[ "$(file_size "$SAM3_CKPT")" -eq "$SAM3_SIZE" ]] || die "$SAM3_CKPT is not the expected file; move it away and rerun"
  echo "ok: $SAM3_CKPT"
}

image_count() { if [[ -d "$coco/train2014" ]]; then find "$coco/train2014" -name '*.jpg' | wc -l | tr -d ' '; else echo 0; fi; }

get_coco() {
  local instances="$coco/annotations/instances_train2014.json"
  if [[ ! -f "$instances" ]]; then
    command -v unzip > /dev/null || die "unzip is not installed"
    fetch "$ANNOTATIONS_URL" "$coco/annotations_trainval2014.zip" "$ANNOTATIONS_SIZE"
    unzip -oq "$coco/annotations_trainval2014.zip" annotations/instances_train2014.json -d "$coco"
    rm "$coco/annotations_trainval2014.zip"
  fi
  [[ "$(sha256 "$instances")" == "$INSTANCES_SHA256" ]] || die "$instances: wrong sha256; delete it and rerun"
  echo "ok: $instances"

  # The zip is removed only after a complete extraction, so its presence means "not finished".
  if [[ -f "$coco/train2014.zip" || "$(image_count)" -ne "$IMAGES_COUNT" ]]; then
    command -v unzip > /dev/null || die "unzip is not installed"
    fetch "$IMAGES_URL" "$coco/train2014.zip" "$IMAGES_SIZE"
    unzip -oq "$coco/train2014.zip" -d "$coco"  # also checks every file's CRC
    [[ "$(image_count)" -eq "$IMAGES_COUNT" ]] || die "$coco/train2014 has $(image_count) images, expected $IMAGES_COUNT"
    rm "$coco/train2014.zip"
  fi
  echo "ok: $coco/train2014 ($IMAGES_COUNT images)"
}

# Total size from a one-byte range request: also proves that the server can resume downloads.
remote_size() { curl -fsSL -r 0-0 -D - -o /dev/null "$1" | tr -d '\r' | sed -n 's#^[Cc]ontent-[Rr]ange: bytes 0-0/##p' | tail -n 1; }

check() {
  local ok=0 url size remote
  while read -r url size; do
    remote="$(remote_size "$url" || true)"
    if [[ "$remote" == "$size" ]]; then
      echo "ok: $url ($size bytes, resumable)"
    else
      echo "MISMATCH: $url: server says '${remote:-no answer}', expected $size" >&2
      ok=1
    fi
  done <<< "$SAM3_URL $SAM3_SIZE
$IMAGES_URL $IMAGES_SIZE
$ANNOTATIONS_URL $ANNOTATIONS_SIZE"
  return "$ok"
}

case "${1:-all}" in
  all) get_sam3; get_coco ;;
  sam3) get_sam3 ;;
  coco) get_coco ;;
  --check) check ;;
  *) sed -n '2,9p' "$0" >&2; exit 2 ;;
esac
