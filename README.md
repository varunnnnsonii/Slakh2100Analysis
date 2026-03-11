# Slakh2100 Audio Analysis Pipeline

A comprehensive data analysis and feature extraction pipeline for the Slakh2100 dataset. This project performs high-level metadata analysis, MIDI inspection, and deep audio feature extraction (stems vs. mix) ready for machine learning.

## Project Structure

```text
.AudioAnalysis/
├── config/           # Configuration and environment secrets
├── data/             # Dataset storage
│   ├── raw/          # Raw Slakh2100 track subsets (ignored by git)
│   └── processed/    # ML-ready features (.csv, .npy)
├── docs/             # Project documentation and walkthroughs
├── notebooks/        # Exploration and prototyping notebooks
├── reports/          # Visual analysis outputs
│   └── figures/      # Publication-quality charts (PNG)
├── src/              # Source code
│   ├── core/         # Shared processing logic
│   ├── pipelines/    # High-level analysis scripts
│   └── utils/        # Utility helpers
├── .gitignore        # Standard python / data git ignore
├── README.md         # Project overview
└── requirements.txt  # Python dependencies
```

## Features

- **Metadata Analysis**: Distribution of instrument classes, loudness, and rendering status.
- **MIDI Analysis**: Note counts, pitch ranges, and density metrics.
- **Deep Audio Analysis**:
  - 45-dimensional per-frame feature extraction (MFCCs, Spectral, RMS, ZCR).
  - Stem-to-mix contribution metrics (Energy ratio, spectral similarity, chroma correlation).
  - ML-ready exports in CSV and NPY formats.
- **Visualizations**: 22+ charts covering temporal, spectral, and categorical data.

## Getting Started

1. **Environment Setup**:
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # Windows
   pip install -r requirements.txt
   ```

2. **Run Basic Analysis**:
   ```bash
   python src/pipelines/analyse_slakh.py
   ```

3. **Run Deep Pipeline**:
   ```bash
   python src/pipelines/deep_analysis.py
   ```

## ML Representations

The `data/processed/` folder contains:
- `track_summary.csv`: Global features per track.
- `stem_features.csv`: Aggregated features per stem.
- `stem_contributions.csv`: Numerical metrics of how each stem affects the final mix.
- `*.npy`: High-resolution frame-by-frame feature matrices for sequence modeling.
