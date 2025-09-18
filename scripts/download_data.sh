#!/usr/bin/env bash
set -euo pipefail

# Usage: ./scripts/download_data.sh [data_dir]
DATA_DIR=${1:-data}
mkdir -p "$DATA_DIR"

log() { printf '==> %s\n' "$*"; }

download() {
  local url=$1
  local dest=$2
  if [[ -s "$dest" ]]; then
    log "Skipping existing $(basename "$dest")"
    return
  fi
  log "Downloading $(basename "$dest")"
  curl -L --fail --retry 5 --continue-at - --output "$dest" "$url"
}

# Multistream article slices (first four chunks)
declare -a WIKI_SLICES=(
  "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream1.xml-p1p41242.bz2"
  "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream2.xml-p41243p151573.bz2"
  "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream3.xml-p151574p311329.bz2"
  "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream4.xml-p311330p558391.bz2"
)

for url in "${WIKI_SLICES[@]}"; do
  fname=$(basename "$url")
  download "$url" "$DATA_DIR/$fname"
  # Decompress the first slice for convenience if not already present
  if [[ "$fname" == *multistream1.xml-p1p41242.bz2 ]]; then
    out="${DATA_DIR}/${fname%.bz2}"
    if [[ ! -s "$out" ]]; then
      if command -v pbzip2 >/dev/null 2>&1; then
        log "Decompressing $fname with pbzip2"
        pbzip2 -dk "$DATA_DIR/$fname"
      else
        log "Decompressing $fname with bunzip2"
        bunzip2 -k "$DATA_DIR/$fname"
      fi
    else
      log "Found existing $(basename "$out")"
    fi
  fi
done

# Figshare articletopic dump (all languages)
FIG_URL="https://figshare.com/ndownloader/files/26338159"
FIG_ARCHIVE="$DATA_DIR/figshare_articletopic.tar.bz2"
download "$FIG_URL" "$FIG_ARCHIVE"

# Decompress articletopic archive
if [[ ! -s "$DATA_DIR/articletopic_all.tsv" ]]; then
  if command -v pbzip2 >/dev/null 2>&1; then
    log "Decompressing articletopic dump with pbzip2"
    pbzip2 -dk "$FIG_ARCHIVE"
  else
    log "Decompressing articletopic dump with bunzip2"
    bunzip2 -k "$FIG_ARCHIVE"
  fi
  mv "$DATA_DIR/figshare_articletopic.tar" "$DATA_DIR/articletopic_all.tsv"
else
  log "Found existing articletopic_all.tsv"
fi

# Filter to enwiki rows
if [[ ! -s "$DATA_DIR/articletopic_enwiki.tsv" ]]; then
  log "Filtering articletopic TSV for enwiki rows"
  if command -v rg >/dev/null 2>&1; then
    rg '^enwiki\t' "$DATA_DIR/articletopic_all.tsv" > "$DATA_DIR/articletopic_enwiki.tsv"
  else
    grep '^enwiki' "$DATA_DIR/articletopic_all.tsv" > "$DATA_DIR/articletopic_enwiki.tsv"
  fi
else
  log "Found existing articletopic_enwiki.tsv"
fi

log "All downloads complete."
