# Deep Audio Analysis Pipeline — Mix, Stems, Contributions & ML Features

Build a comprehensive analysis pipeline that extracts features from the mix and every stem, quantifies how each stem contributes to the mix, and outputs ML-ready numerical representations.

## Proposed Changes

### New Script

#### [NEW] [deep_analysis.py](file:///d:/Projects/.AudioAnalysis/src/analyse/deep_analysis.py)

A single script with four major sections, processing all 10 tracks:

---

### 1. Mix Analysis

For each track's `mix.flac`, extract:

| Feature Group | Features |
|---|---|
| **Temporal** | RMS energy (per-frame), zero-crossing rate, tempo/beat frames |
| **Spectral** | Spectral centroid, bandwidth, rolloff, flatness, contrast (7 bands) |
| **Cepstral** | 13 MFCCs + Δ + Δ² (39 dims) |
| **Tonal** | 12-dim chroma (CQT-based), tonnetz (6-dim) |
| **Spectrogram** | Mel spectrogram, STFT magnitude |

Outputs per-track summary stats (mean/std of each feature) + per-frame time-series.

---

### 2. Per-Stem Analysis

For each stem FLAC in `stems/`, extract the **same feature set** as the mix. This gives a direct comparable feature vector for every stem.

---

### 3. Stem-to-Mix Contribution Analysis

Quantify how each stem affects the mix using:

| Metric | Description |
|---|---|
| **Energy contribution** | `RMS(stem)² / Σ RMS(all stems)²` — fraction of total energy |
| **Spectral similarity** | Cosine similarity between stem's mean spectrum and mix's mean spectrum |
| **MFCC distance** | Euclidean distance between stem and mix MFCC means |
| **Chroma correlation** | Pearson correlation of chroma vectors (tonal agreement) |
| **Spectral centroid delta** | How much the stem's brightness differs from the mix |
| **Frequency band energy** | Energy in low (0–300 Hz), mid (300–2 kHz), high (2–10 kHz) bands per stem |

These metrics show **what** each stem contributes (bass energy, treble brightness, harmonic content) and **how much**.

---

### 4. ML-Ready Numerical Representations

Save structured data to `d:\Projects\.AudioAnalysis\output\features\`:

| File | Shape | Description |
|---|---|---|
| `track_summary.csv` | (10, ~50) | Per-track summary: mean/std of all features for the mix |
| `stem_features.csv` | (~100, ~55) | Per-stem summary: track, stem_id, inst_class, mean/std of all features |
| `stem_contributions.csv` | (~100, ~12) | Per-stem: energy_ratio, spectral_sim, mfcc_dist, chroma_corr, band energies |
| `mix_frames_{track}.npy` | (N_frames, 39+) | Per-frame mix features (MFCCs, spectral) for sequence models |
| `stem_frames_{track}_{stem}.npy` | (N_frames, 39+) | Per-frame stem features |

> [!IMPORTANT]
> The CSV files are designed to be directly loadable with `pandas.read_csv()` for traditional ML models (Random Forest, XGBoost, etc.), and the `.npy` frame files for sequence models (LSTM, Transformer).

---

### Visualizations (saved to `output/`)

| # | Visualization |
|---|---|
| 17 | Energy contribution pie chart (per track, showing stem %) |
| 18 | Spectral centroid comparison: mix vs. all stems (grouped bar) |
| 19 | MFCC heatmap for mix vs. individual stems (side-by-side) |
| 20 | Frequency band energy breakdown per stem (stacked bar) |
| 21 | Chroma correlation matrix (stems vs. mix) |
| 22 | Feature importance / contribution summary heatmap |

---

## Verification Plan

### Automated Tests
- Run: `d:\Projects\.AudioAnalysis\venv\Scripts\python.exe d:\Projects\.AudioAnalysis\src\analyse\deep_analysis.py`
- Check all CSV/NPY files created in `output/features/`
- Check all new PNG visualizations in `output/`

### Manual Verification
- Load `stem_features.csv` and `stem_contributions.csv` with pandas to verify shape and columns
