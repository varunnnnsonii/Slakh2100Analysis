"""
Slakh2100 — Deep Audio Analysis Pipeline
==========================================
1. Mix-level feature extraction
2. Per-stem feature extraction
3. Stem-to-mix contribution analysis
4. ML-ready numerical representations (CSV + NPY)
5. Contribution visualizations

Usage (with project venv):
    d:\\Projects\\.AudioAnalysis\\venv\\Scripts\\python.exe src/pipelines/deep_analysis.py
"""

import os, sys, yaml, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import soundfile as sf
from pathlib import Path
from scipy.spatial.distance import cosine as cosine_dist
from scipy.stats import pearsonr

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ────────────────────────────────── paths ────────────────────────────────────
DATA_DIR   = Path(r"d:\Projects\.AudioAnalysis\data\raw")
OUTPUT_DIR = Path(r"d:\Projects\.AudioAnalysis\reports")
FEAT_DIR   = Path(r"d:\Projects\.AudioAnalysis\data\processed")
FEAT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

SR = 22050          # sample rate for all analysis
DURATION = None     # None = full track (use e.g. 60 for testing)
N_MFCC = 13
N_MELS = 128
HOP_LENGTH = 512

# ────────────────────────────────── styling ──────────────────────────────────
sns.set_theme(style="darkgrid", palette="viridis", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "figure.figsize": (12, 6)})


def save_fig(fig, name):
    path = OUTPUT_DIR / "figures" / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ saved {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_features(y, sr):
    """
    Extract a comprehensive feature dict from a mono audio signal.
    Returns both per-frame arrays and summary statistics.
    """
    # ── Temporal ──────────────────────────────────────────────────────────
    rms       = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    zcr       = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)[0]
    tempo_arr = librosa.beat.tempo(y=y, sr=sr, hop_length=HOP_LENGTH)
    tempo     = float(tempo_arr[0]) if len(tempo_arr) > 0 else 0.0

    # ── Spectral ─────────────────────────────────────────────────────────
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP_LENGTH)[0]
    spec_bw   = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=HOP_LENGTH)[0]
    spec_roll = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=HOP_LENGTH)[0]
    spec_flat = librosa.feature.spectral_flatness(y=y, hop_length=HOP_LENGTH)[0]
    spec_con  = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=HOP_LENGTH)  # (7, T)

    # ── Cepstral (MFCCs + deltas) ────────────────────────────────────────
    mfccs       = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                        n_mels=N_MELS, hop_length=HOP_LENGTH)  # (13, T)
    mfcc_delta  = librosa.feature.delta(mfccs)
    mfcc_delta2 = librosa.feature.delta(mfccs, order=2)

    # ── Tonal ────────────────────────────────────────────────────────────
    chroma   = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP_LENGTH)  # (12, T)
    tonnetz  = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)   # (6, T)

    # ── Spectrogram (for downstream use) ─────────────────────────────────
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS,
                                              hop_length=HOP_LENGTH)
    stft_mag = np.abs(librosa.stft(y, hop_length=HOP_LENGTH))

    # ── Per-frame feature matrix (for .npy export) ───────────────────────
    # Stack: MFCCs(13) + Δ(13) + Δ²(13) + spectral(4) + rms(1) + zcr(1)
    # => 45-dim per frame
    n_frames = min(mfccs.shape[1], spec_cent.shape[0], rms.shape[0])
    frame_features = np.vstack([
        mfccs[:, :n_frames],
        mfcc_delta[:, :n_frames],
        mfcc_delta2[:, :n_frames],
        spec_cent[:n_frames].reshape(1, -1),
        spec_bw[:n_frames].reshape(1, -1),
        spec_roll[:n_frames].reshape(1, -1),
        spec_flat[:n_frames].reshape(1, -1),
        rms[:n_frames].reshape(1, -1),
        zcr[:n_frames].reshape(1, -1),
    ])  # (45, n_frames)

    # ── Summary statistics ───────────────────────────────────────────────
    def summarise(arr):
        """Return mean and std as a flat dict."""
        if arr.ndim == 1:
            return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}
        return {f"mean_{i}": float(np.mean(arr[i]))
                for i in range(arr.shape[0])} | \
               {f"std_{i}": float(np.std(arr[i]))
                for i in range(arr.shape[0])}

    summary = {}
    summary["rms_mean"]       = float(np.mean(rms))
    summary["rms_std"]        = float(np.std(rms))
    summary["zcr_mean"]       = float(np.mean(zcr))
    summary["zcr_std"]        = float(np.std(zcr))
    summary["tempo"]          = tempo
    summary["spec_cent_mean"] = float(np.mean(spec_cent))
    summary["spec_cent_std"]  = float(np.std(spec_cent))
    summary["spec_bw_mean"]   = float(np.mean(spec_bw))
    summary["spec_bw_std"]    = float(np.std(spec_bw))
    summary["spec_roll_mean"] = float(np.mean(spec_roll))
    summary["spec_roll_std"]  = float(np.std(spec_roll))
    summary["spec_flat_mean"] = float(np.mean(spec_flat))
    summary["spec_flat_std"]  = float(np.std(spec_flat))
    for i in range(N_MFCC):
        summary[f"mfcc{i}_mean"] = float(np.mean(mfccs[i]))
        summary[f"mfcc{i}_std"]  = float(np.std(mfccs[i]))
    for i in range(12):
        summary[f"chroma{i}_mean"] = float(np.mean(chroma[i]))
    for i in range(6):
        summary[f"tonnetz{i}_mean"] = float(np.mean(tonnetz[i]))

    return {
        "summary": summary,
        "frame_features": frame_features,      # (45, T)
        "rms": rms,
        "spec_cent": spec_cent,
        "mfccs": mfccs,
        "chroma": chroma,
        "mel_spec": mel_spec,
        "stft_mag": stft_mag,
        "spec_bw": spec_bw,
        "spec_flat": spec_flat,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CONTRIBUTION METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_frequency_band_energy(stft_mag, sr, hop_length=HOP_LENGTH):
    """Compute energy in low / mid / high frequency bands."""
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2 * (stft_mag.shape[0] - 1))
    total_energy = float(np.sum(stft_mag ** 2))
    if total_energy == 0:
        return {"low_energy": 0.0, "mid_energy": 0.0, "high_energy": 0.0}

    low_mask  = freqs <= 300
    mid_mask  = (freqs > 300) & (freqs <= 2000)
    high_mask = freqs > 2000

    return {
        "low_energy":  float(np.sum(stft_mag[low_mask]  ** 2) / total_energy),
        "mid_energy":  float(np.sum(stft_mag[mid_mask]  ** 2) / total_energy),
        "high_energy": float(np.sum(stft_mag[high_mask] ** 2) / total_energy),
    }


def compute_contributions(mix_feat, stem_feats, stem_ids):
    """
    Compute how each stem contributes to the mix.
    Returns a list of dicts, one per stem.
    """
    # Total energy across all stems (sum of squares)
    total_stem_energy = sum(np.mean(sf["rms"] ** 2) for sf in stem_feats.values())

    rows = []
    for sid in stem_ids:
        sf = stem_feats[sid]
        row = {"stem_id": sid}

        # 1) Energy contribution ratio
        stem_energy = float(np.mean(sf["rms"] ** 2))
        row["energy_ratio"] = stem_energy / total_stem_energy if total_stem_energy > 0 else 0

        # 2) Spectral similarity (cosine sim of mean spectra)
        mix_spec_mean  = np.mean(mix_feat["stft_mag"], axis=1)
        stem_spec_mean = np.mean(sf["stft_mag"], axis=1)
        # Pad shorter to match
        min_len = min(len(mix_spec_mean), len(stem_spec_mean))
        cos_sim = 1 - cosine_dist(mix_spec_mean[:min_len], stem_spec_mean[:min_len])
        row["spectral_similarity"] = float(cos_sim) if not np.isnan(cos_sim) else 0.0

        # 3) MFCC distance (euclidean of means)
        mix_mfcc_mean  = np.mean(mix_feat["mfccs"], axis=1)
        stem_mfcc_mean = np.mean(sf["mfccs"], axis=1)
        row["mfcc_distance"] = float(np.linalg.norm(mix_mfcc_mean - stem_mfcc_mean))

        # 4) Chroma correlation
        mix_chroma_mean  = np.mean(mix_feat["chroma"], axis=1)
        stem_chroma_mean = np.mean(sf["chroma"], axis=1)
        corr, _ = pearsonr(mix_chroma_mean, stem_chroma_mean)
        row["chroma_correlation"] = float(corr) if not np.isnan(corr) else 0.0

        # 5) Spectral centroid delta
        row["centroid_delta"] = float(
            np.mean(sf["spec_cent"]) - np.mean(mix_feat["spec_cent"])
        )

        # 6) Frequency band energy
        bands = compute_frequency_band_energy(sf["stft_mag"], SR)
        row.update(bands)

        # 7) RMS mean for reference
        row["rms_mean"] = float(np.mean(sf["rms"]))

        rows.append(row)

    return rows


# ══════════════════════════════════════════════════════════════════════════════
#  VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════

def viz_energy_contribution(contribs_df, track_name):
    """Pie chart of energy contribution per stem."""
    df = contribs_df[contribs_df["track"] == track_name].copy()
    if df.empty:
        return
    labels = [f"{r.stem_id} ({r.inst_class})" for _, r in df.iterrows()]
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = sns.color_palette("husl", len(df))
    wedges, texts, autotexts = ax.pie(
        df["energy_ratio"], labels=labels, autopct="%1.1f%%",
        colors=colors, startangle=90, textprops={"fontsize": 9},
        pctdistance=0.82)
    for t in autotexts:
        t.set_fontweight("bold")
        t.set_fontsize(8)
    ax.set_title(f"Energy Contribution — {track_name}", fontsize=13)
    fig.tight_layout()
    save_fig(fig, f"17_energy_contribution_{track_name}")


def viz_spectral_centroid_comparison(contribs_df, mix_summaries, track_name):
    """Grouped bar: mix centroid vs each stem centroid."""
    df = contribs_df[contribs_df["track"] == track_name].copy()
    if df.empty:
        return
    mix_cent = mix_summaries[track_name]["spec_cent_mean"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    stem_cents = [mix_cent + row.centroid_delta for _, row in df.iterrows()]
    labels = [f"{r.stem_id}\n({r.inst_class[:6]})" for _, r in df.iterrows()]

    ax.bar(x - 0.2, [mix_cent] * len(df), 0.35, label="Mix", color="#3498DB", alpha=0.7)
    ax.bar(x + 0.2, stem_cents, 0.35, label="Stem", color="#E74C3C", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Spectral Centroid (Hz)")
    ax.set_title(f"Spectral Centroid: Mix vs. Stems — {track_name}")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, f"18_centroid_comparison_{track_name}")


def viz_mfcc_heatmap(mix_feat, stem_feats, track_name):
    """Side-by-side MFCC heatmaps: mix + first 4 stems."""
    stems_to_show = list(stem_feats.keys())[:4]
    n_plots = 1 + len(stems_to_show)
    fig, axes = plt.subplots(1, n_plots, figsize=(4 * n_plots, 4), sharey=True)

    # Mix
    librosa.display.specshow(mix_feat["mfccs"][:, :200], x_axis="frames",
                             ax=axes[0], cmap="coolwarm")
    axes[0].set_title("Mix", fontsize=10)
    axes[0].set_ylabel("MFCC Coeff")

    for i, sid in enumerate(stems_to_show):
        librosa.display.specshow(stem_feats[sid]["mfccs"][:, :200], x_axis="frames",
                                 ax=axes[i + 1], cmap="coolwarm")
        axes[i + 1].set_title(sid, fontsize=10)

    fig.suptitle(f"MFCC Comparison — {track_name}", fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, f"19_mfcc_heatmap_{track_name}")


def viz_freq_band_breakdown(contribs_df, track_name):
    """Stacked bar: low/mid/high frequency band energy per stem."""
    df = contribs_df[contribs_df["track"] == track_name].copy()
    if df.empty:
        return
    labels = [f"{r.stem_id}\n({r.inst_class[:6]})" for _, r in df.iterrows()]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))

    ax.bar(x, df["low_energy"],  label="Low (0–300 Hz)", color="#2ECC71")
    ax.bar(x, df["mid_energy"],  bottom=df["low_energy"],
           label="Mid (300–2k Hz)", color="#F39C12")
    ax.bar(x, df["high_energy"],
           bottom=df["low_energy"].values + df["mid_energy"].values,
           label="High (2k–10k Hz)", color="#E74C3C")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Energy Fraction")
    ax.set_title(f"Frequency Band Energy Breakdown — {track_name}")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_fig(fig, f"20_freq_band_breakdown_{track_name}")


def viz_chroma_correlation(contribs_df, track_name):
    """Bar chart of chroma correlation between each stem and the mix."""
    df = contribs_df[contribs_df["track"] == track_name].copy()
    if df.empty:
        return
    labels = [f"{r.stem_id} ({r.inst_class[:8]})" for _, r in df.iterrows()]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("RdYlGn", len(df))
    sorted_idx = df["chroma_correlation"].argsort().values
    bars = ax.barh([labels[i] for i in sorted_idx],
                   df["chroma_correlation"].values[sorted_idx],
                   color=[colors[i] for i in range(len(sorted_idx))])
    ax.set_xlabel("Pearson Correlation with Mix Chroma")
    ax.set_title(f"Chroma Correlation (Tonal Agreement) — {track_name}")
    ax.axvline(x=0, color="gray", linewidth=0.5)
    fig.tight_layout()
    save_fig(fig, f"21_chroma_correlation_{track_name}")


def viz_contribution_heatmap(contribs_df, track_name):
    """Heatmap of all contribution metrics per stem."""
    df = contribs_df[contribs_df["track"] == track_name].copy()
    if df.empty:
        return
    cols = ["energy_ratio", "spectral_similarity", "mfcc_distance",
            "chroma_correlation", "centroid_delta", "low_energy",
            "mid_energy", "high_energy", "rms_mean"]
    labels = [f"{r.stem_id} ({r.inst_class[:8]})" for _, r in df.iterrows()]

    # Normalise columns to 0-1 for heatmap
    matrix = df[cols].copy()
    for c in cols:
        rng = matrix[c].max() - matrix[c].min()
        if rng > 0:
            matrix[c] = (matrix[c] - matrix[c].min()) / rng
        else:
            matrix[c] = 0

    fig, ax = plt.subplots(figsize=(12, max(4, len(df) * 0.5)))
    sns.heatmap(matrix.values, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=[c.replace("_", "\n") for c in cols],
                yticklabels=labels, ax=ax, linewidths=0.5)
    ax.set_title(f"Contribution Summary (normalised) — {track_name}", fontsize=13)
    fig.tight_layout()
    save_fig(fig, f"22_contribution_heatmap_{track_name}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def load_metadata(data_dir):
    tracks = []
    for td in sorted(data_dir.iterdir()):
        mp = td / "metadata.yaml"
        if mp.exists():
            with open(mp, "r", encoding="utf-8") as f:
                meta = yaml.safe_load(f)
            tracks.append({"name": td.name, "path": td, "meta": meta})
    return tracks


def main():
    print("=" * 70)
    print("  Slakh2100 — Deep Audio Analysis Pipeline")
    print("=" * 70)

    tracks = load_metadata(DATA_DIR)
    print(f"\n▸ Found {len(tracks)} tracks\n")

    all_mix_summaries   = {}      # track_name -> summary dict
    all_stem_rows       = []      # list of dicts for stem_features.csv
    all_contrib_rows    = []      # list of dicts for stem_contributions.csv

    for ti, track in enumerate(tracks):
        tname = track["name"]
        tpath = track["path"]
        meta  = track["meta"]
        stems_meta = meta.get("stems", {})

        print(f"{'─' * 70}")
        print(f"  [{ti+1}/{len(tracks)}]  {tname}")
        print(f"{'─' * 70}")

        # ── 1. Mix analysis ──────────────────────────────────────────────
        mix_path = tpath / "mix.flac"
        if not mix_path.exists():
            print(f"    ⚠ mix.flac not found, skipping")
            continue

        print(f"  ▸ Analysing mix …")
        y_mix, _ = librosa.load(str(mix_path), sr=SR, duration=DURATION)
        mix_feat = extract_features(y_mix, SR)

        mix_summary = mix_feat["summary"].copy()
        mix_summary["track"] = tname
        mix_summary["duration_sec"] = float(len(y_mix) / SR)
        all_mix_summaries[tname] = mix_summary

        # Save per-frame mix features
        np.save(FEAT_DIR / f"mix_frames_{tname}.npy",
                mix_feat["frame_features"].T.astype(np.float32))
        print(f"    ✓ mix frames: {mix_feat['frame_features'].shape[1]} frames × "
              f"{mix_feat['frame_features'].shape[0]} dims")

        # ── 2. Stem analysis ─────────────────────────────────────────────
        stems_dir = tpath / "stems"
        stem_feats = {}
        rendered_stems = []

        for sid, sinfo in sorted(stems_meta.items()):
            if not sinfo.get("audio_rendered"):
                continue
            stem_path = stems_dir / f"{sid}.flac"
            if not stem_path.exists():
                continue

            print(f"  ▸ Analysing stem {sid} ({sinfo.get('inst_class', '?')}) …")
            y_stem, _ = librosa.load(str(stem_path), sr=SR, duration=DURATION)
            sf_data = extract_features(y_stem, SR)
            stem_feats[sid] = sf_data
            rendered_stems.append(sid)

            # Summary row for stem_features.csv
            row = sf_data["summary"].copy()
            row["track"]      = tname
            row["stem_id"]    = sid
            row["inst_class"] = sinfo.get("inst_class", "Unknown")
            row["midi_prog"]  = sinfo.get("midi_program_name", "Unknown")
            row["is_drum"]    = sinfo.get("is_drum", False)
            row["duration_sec"] = float(len(y_stem) / SR)
            all_stem_rows.append(row)

            # Save per-frame stem features
            np.save(FEAT_DIR / f"stem_frames_{tname}_{sid}.npy",
                    sf_data["frame_features"].T.astype(np.float32))

        print(f"    ✓ {len(stem_feats)} stems analysed")

        # ── 3. Contribution analysis ─────────────────────────────────────
        if stem_feats:
            print(f"  ▸ Computing contributions …")
            contribs = compute_contributions(mix_feat, stem_feats, rendered_stems)
            for row in contribs:
                row["track"] = tname
                row["inst_class"] = stems_meta.get(row["stem_id"], {}).get("inst_class", "?")
            all_contrib_rows.extend(contribs)
            print(f"    ✓ contributions computed for {len(contribs)} stems")

    # ══════════════════════════════════════════════════════════════════════
    #  4. SAVE ML-READY CSVs
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'═' * 70}")
    print(f"  Saving ML-ready data to {FEAT_DIR}")
    print(f"{'═' * 70}")

    # Track summary
    track_df = pd.DataFrame(list(all_mix_summaries.values()))
    track_df.to_csv(FEAT_DIR / "track_summary.csv", index=False)
    print(f"  ✓ track_summary.csv       : {track_df.shape}")

    # Stem features
    stem_df = pd.DataFrame(all_stem_rows)
    # Reorder columns: identifiers first
    id_cols = ["track", "stem_id", "inst_class", "midi_prog", "is_drum", "duration_sec"]
    feat_cols = [c for c in stem_df.columns if c not in id_cols]
    stem_df = stem_df[id_cols + feat_cols]
    stem_df.to_csv(FEAT_DIR / "stem_features.csv", index=False)
    print(f"  ✓ stem_features.csv       : {stem_df.shape}")

    # Stem contributions
    contrib_df = pd.DataFrame(all_contrib_rows)
    id_cols_c = ["track", "stem_id", "inst_class"]
    metric_cols = [c for c in contrib_df.columns if c not in id_cols_c]
    contrib_df = contrib_df[id_cols_c + metric_cols]
    contrib_df.to_csv(FEAT_DIR / "stem_contributions.csv", index=False)
    print(f"  ✓ stem_contributions.csv  : {contrib_df.shape}")

    # ══════════════════════════════════════════════════════════════════════
    #  5. VISUALIZATIONS (for first 2 tracks as examples)
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'═' * 70}")
    print(f"  Generating contribution visualizations")
    print(f"{'═' * 70}")

    viz_tracks = [t["name"] for t in tracks[:2]]
    for vt in viz_tracks:
        print(f"\n  ── {vt} ──")
        viz_energy_contribution(contrib_df, vt)
        viz_spectral_centroid_comparison(contrib_df, all_mix_summaries, vt)
        viz_freq_band_breakdown(contrib_df, vt)
        viz_chroma_correlation(contrib_df, vt)
        viz_contribution_heatmap(contrib_df, vt)

    # MFCC heatmap needs the actual feature data, so re-load first track only
    t0 = tracks[0]
    print(f"\n  ── MFCC comparison for {t0['name']} ──")
    y_mix0, _ = librosa.load(str(t0["path"] / "mix.flac"), sr=SR, duration=DURATION)
    mix_feat0 = extract_features(y_mix0, SR)
    stem_feats0 = {}
    for sid, sinfo in sorted(t0["meta"].get("stems", {}).items()):
        sp = t0["path"] / "stems" / f"{sid}.flac"
        if sp.exists() and sinfo.get("audio_rendered"):
            y_s, _ = librosa.load(str(sp), sr=SR, duration=DURATION)
            stem_feats0[sid] = extract_features(y_s, SR)
    viz_mfcc_heatmap(mix_feat0, stem_feats0, t0["name"])

    # ── Print summary ────────────────────────────────────────────────────
    print(f"\n{'═' * 70}")
    print(f"  ✅  Pipeline complete!")
    print(f"  CSVs + NPY features → {FEAT_DIR}")
    print(f"  Visualizations      → {OUTPUT_DIR}")
    print(f"{'═' * 70}")

    # Quick stats
    npy_files = list(FEAT_DIR.glob("*.npy"))
    print(f"\n  Summary:")
    print(f"    Tracks processed        : {len(all_mix_summaries)}")
    print(f"    Stems analysed          : {len(all_stem_rows)}")
    print(f"    Stem contribution rows  : {len(all_contrib_rows)}")
    print(f"    NPY frame files         : {len(npy_files)}")
    print(f"    CSV files               : 3")


if __name__ == "__main__":
    main()
