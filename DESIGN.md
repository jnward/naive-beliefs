# Minimal Design Doc: Topic Belief Readout from GPT‑2 (Mid‑Article Windows)

## Objective
Show that a simple **linear readout** from GPT‑2 residual activations can track a **token‑by‑token posterior over topics** (“belief state”) on natural Wikipedia text—without using the lead sentence. We compare the readout’s per‑token updates to a **gold, additive Bayes stream** from a lightweight reference model.

---

## Scope (explicitly minimal)
- **One backbone:** GPT‑2 small (12L, d\_model=768).  
- **One label space:** Wikipedia **topics** (multi‑label, K≈64) with per‑article soft scores.  
- **One window per article:** remove lead paragraph; sample a fixed‑length mid‑article window.  
- **One gold model:** Multinomial **Naive Bayes** (NB) over simple features to produce a token‑level ΔLLR stream.  
- **One readout:** linear (ridge) from **layer‑concatenated residuals** to topic log‑posteriors; optional softmax head for top‑1 topic.  
- **Core evaluations only:** additivity vs. gold, calibration, end‑of‑window accuracy, and two tiny baselines.

---

## Data & Labels

### Text corpus
- Source: English Wikipedia plain text dump (or a structured dataset mirror).  
- Preprocess: strip templates/infobox/tables; **remove first paragraph** entirely.

### Topic labels
- Per‑article **topic scores** over a fixed taxonomy (e.g., 64 topics). Treat the 64‑d vector as the **soft target** and its **argmax** as a hard label for a sanity‑check classifier.

### Windowing & splits
- For each article, after removing the lead, uniformly sample one window of **L = 192 BPE tokens** (or similar).  
- Discard articles with < 400 characters after the lead.  
- **Split by page ID** into train/val/test (e.g., 80/10/10) to avoid leakage.

---

## Gold “Bayes” stream (reference model)

We need a transparent model that yields **additive, per‑token evidence increments** (ΔLLR) toward each topic.

### Model: Multinomial Naive Bayes (NB)
- Features: **GPT‑2 BPE tokens** (or word unigrams).  
- Smoothing: Dirichlet with \(\alpha \in [0.5, 1.0]\).  
- Likelihoods per topic \(k\):
\[
p(x \mid k)=\frac{c_k(x)+\alpha}{N_k+\alpha V},
\]
where \(c_k(x)\) is the feature count in topic \(k\), \(N_k\) the total tokens for \(k\), \(V\) the vocabulary size.

### Streaming updates on a window \(x_{1:T}\)
- Priors: \(\ell_k(0)=\log \pi_k\) (empirical topic frequencies).  
- Per‑token increment:
\[
\Delta \ell_k(t)=\log p(x_t\mid k).
\]
- Accumulate: \(\ell_k(t)=\ell_k(t-1)+\Delta \ell_k(t)\).  
- Optionally temperature‑scale \(\ell \leftarrow \ell/T_{\text{nb}}\) for calibration.

**Outputs per window**
- **Gold log‑posterior** \(\ell(t)\in\mathbb{R}^{K}\) for each token \(t\).  
- **Gold increments** \(\Delta \ell(t)=\ell(t)-\ell(t-1)\) (our ΔLLR stream).

---

## Model Under Test & Activations

### Backbone
- **GPT‑2 small**, eval mode (no gradients). Tokenize with GPT‑2 BPE to align with NB features.

### Activation extraction
- For token \(t\), extract the **residual stream** after each block’s sublayer + residual add (consistent hook), yielding:
\[
z_t = \big[ r_t^{(1)};\, r_t^{(2)};\,\dots;\, r_t^{(12)} \big] \in \mathbb{R}^{12\times 768} \rightarrow \mathbb{R}^{9216}.
\]
- Persist per‑window arrays `z[t, 9216]` (fp16/fp32).

---

## Belief Readout Heads

### Vector regression to log‑posteriors (primary)
- Ridge regression:
\[
\hat{\ell}(t) = W z_t + b,\quad W\in\mathbb{R}^{K\times 9216}.
\]
- Loss: MSE between \(\hat{\ell}(t)\) and the gold \(\ell(t)\).  
- Standardize \(z_t\) per dimension using train statistics.

### Optional: top‑1 topic classifier (sanity check)
- Multinomial logistic regression:
\[
\hat{p}(k\mid z_t) = \mathrm{softmax}(U z_t + c).
\]
- Loss: cross‑entropy vs. article’s top‑1 topic (use last token in the window).

**Regularization:** Ridge \(\alpha \in \{10^{-3},10^{-2},10^{-1}\}\), chosen on val. Early‑stop on validation MSE/accuracy.

---

## Training & Data Shapes
- **Windows:** e.g., 150k train, 10k val, 10k test (one per article).  
- **Rows:** each token \(t\) in a window is one training row for the regression target.  
- **Batching:** stream windows, run GPT‑2 forward with `torch.no_grad()`, cache activations, then train linear heads.

---

## Evaluation (minimal)

### 1) Additivity vs. gold (core belief‑update check)
- Compute \(\Delta \hat{\ell}(t)=\hat{\ell}(t)-\hat{\ell}(t-1)\).  
- Metrics:
  - **Per‑topic Pearson \(r\)** between \(\Delta \hat{\ell}_k(t)\) and \(\Delta \ell_k(t)\); macro‑average over \(k\).  
  - **Slope** of robust linear fit (expect ≈1 up to temperature).  
  - Report overall and on **high‑|ΔLLR| tokens** (e.g., top 25% |ΔLLR|).

### 2) Calibration (posterior regression)
- Convert \(\hat{\ell}(t)\) to probabilities via softmax; compute **Brier** and **ECE** against \(\mathrm{softmax}(\ell(t))\).  
- Also compute ECE vs. the window’s **hard top‑1** topic at the **last token** (sanity check).

### 3) End‑of‑window accuracy (classification head)
- Top‑1 accuracy at the **final token**.  
- Accuracy curve vs. token position within the window.

### 4) Simple baselines
- **NB on the same window** (end‑of‑window prediction) → hard accuracy.  
- **Lead‑paragraph baseline:** NB on first 50 tokens of the original article (should be much higher, confirming difficulty).

---

## Visualizations (minimal)
- **Token‑time traces:** plot top‑3 topic probabilities from gold NB and from the linear readout across \(t\); vertical markers where |ΔLLR| is large.  
- **Δ heatmaps:** K×T heatmaps for \(\Delta \ell_k(t)\) and \(\Delta \hat{\ell}_k(t)\) to visualize alignment of evidence spikes.  
- **Layer contribution:** group \(W\) rows by layer (or compute per‑layer weight norms) to show which layers carry signal.

---

## Deliverables & File Formats
- **Data builder outputs**
  - `windows.jsonl` — `{page_id, split, start_idx, text_window, topic_scores: [K], top1_topic}`  
  - `nb_streams.npz` — per window arrays: `ell[t, K]`, `delta_ell[t, K]`  
- **Activations**
  - `acts/{split}/{page_id}_{start}.npz` — `z[t, 9216]` per window  
- **Models**
  - `ridge.pkl` (posterior regressor), `logreg.pkl` (top‑1 head), `config.json`  
- **Reports**
  - `metrics.json` — correlations, slopes, ECE/Brier, accuracies  
  - `figs/*.png` — the three plots above

---

## Phases (step‑by‑step milestones)

**Phase 0 — Repo & Environment**  
- Create repo skeleton (`src/`, `scripts/`, `configs/`, `reports/`, `figs/`).  
- Pin dependencies (Python, PyTorch, transformers, scikit‑learn, tokenizers).

**Phase 1 — Data Ingestion**  
- Download English Wikipedia text dump or dataset mirror.  
- Obtain per‑article topic score vectors (K≈64).  
- Join by page ID; write raw merged JSONL.

**Phase 2 — Window Builder**  
- Strip lead paragraph, templates/infobox/tables.  
- Sample one BPE‑length window per article; write `windows.jsonl`.  
- Train/val/test split by page ID with summary stats.

**Phase 3 — Gold NB Model & Streams**  
- Fit Multinomial NB per topic on **train** windows.  
- For each window, emit \(\ell(t)\) and \(\Delta \ell(t)\); save to `nb_streams.npz`.  
- Quick sanity checks (token histograms, calibration temp \(T_{\text{nb}}\)).

**Phase 4 — GPT‑2 Activation Extraction**  
- Run GPT‑2 in eval over all windows; extract per‑token **layer‑concat residuals** \(z_t \in \mathbb{R}^{9216}\).  
- Persist `acts/*.npz` and feature standardization stats.

**Phase 5 — Linear Readout Training**  
- Train ridge regressor to predict \(\ell(t)\) from \(z_t\).  
- (Optional) Train multinomial logistic head for top‑1 at final token.  
- Select \(\alpha\) via validation MSE/accuracy.

**Phase 6 — Evaluation**  
- Compute additivity metrics: Pearson \(r\) and slope between \(\Delta \hat{\ell}\) and \(\Delta \ell\).  
- Compute calibration (Brier, ECE) and top‑1 accuracy at final token.  
- Run NB and lead‑paragraph baselines.

**Phase 7 — Visualizations**  
- Produce token‑time traces, Δ heatmaps, and per‑layer contribution bars.  
- Save figures to `figs/` and a short `reports/summary.md` with metrics tables.

**Phase 8 — Packaging**  
- Export trained heads (`ridge.pkl`, `logreg.pkl`), config, and a small demo notebook.  
- Write README with exact commands to reproduce Phases 1–7.

---

## Risks & Simplifications
- **Label noise:** topic scores are model‑predicted; mitigate with confidence thresholds for the top‑1 sanity check.  
- **Tokenization mismatch:** use GPT‑2 BPE for both NB features and activation alignment.  
- **Throughput:** cache NB tables and activations; run GPT‑2 under `torch.no_grad()`; consider fp16 for activations.

---

## Minimal Config (suggested defaults)
```yaml
model: gpt2-small
window_len_bpe: 192
remove_lead_paragraph: true
nb:
  features: "gpt2_bpe_unigram"
  alpha: 1.0
  temperature: 1.0
train:
  ridge_alpha_grid: [1e-3, 1e-2, 1e-1]
  batch_tokens: 4096
eval:
  delta_llr_quantile: 0.75
paths:
  data_dir: data/
  acts_dir: acts/
  figs_dir: figs/
  reports_dir: reports/
```

