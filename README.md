# Naive Beliefs Experiment

Utilities and scripts to build the dataset and train the linear readout for the GPT-2 belief tracking experiment described in `DESIGN.md`.

## Data preparation

The Wikidata `articletopic` scores dump from Figshare is bzip2-compressed and roughly 2 GB. Because `scripts/prepare_data.py` will repeatedly stream it, it’s faster to decompress once and feed the script the plain TSV. We also recommend filtering for `enwiki` rows before ingestion.

```bash
# 1. Decompress with pbzip2 (parallel bzip2); install via `brew install pbzip2`
pbzip2 -dk -p6 data/figshare_articletopic.tar.bz2

# 2. The archive is just a TSV; rename it for clarity
mv data/figshare_articletopic.tar data/articletopic_all.tsv

# 3. Filter to English rows to reduce size
rg '^enwiki\t' data/articletopic_all.tsv > data/articletopic_enwiki.tsv

# 4. Build the joined article/topic JSONL for slice 1
scripts/prepare_data.py \
  --dump-path data/enwiki-latest-pages-articles-multistream1.xml-p1p41242.bz2 \
  --topic-path data/articletopic_enwiki.tsv \
  --wiki enwiki \
  --processes 1 \
  --min-chars 400
```

Install `rg` via `brew install ripgrep` if needed; `grep '^enwiki'` works too but may be slower.
