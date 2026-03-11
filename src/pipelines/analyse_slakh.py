"""
Slakh2100 Subset — High-Level Data Analysis & Visualizations
=============================================================
Parses metadata, analyzes MIDI files, inspects audio stems,
and generates 16 publication-quality visualizations.

Usage:
    python src/pipelines/analyse_slakh.py
"""

import os
import sys
import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # headless backend
import matplotlib.pyplot as plt
import seaborn as sns
import mido
import librosa
import soundfile as sf
from scipy.fft import fft, fftfreq
from collections import Counter, defaultdict
from pathlib import Path

# ──────────────────────────────────────── paths ──────────────────────────────
DATA_DIR = Path(r"d:\Projects\.AudioAnalysis\data\raw")
OUTPUT_DIR = Path(r"d:\Projects\.AudioAnalysis\reports\figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────── styling ────────────────────────────────
sns.set_theme(style="darkgrid", palette="viridis", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "figure.figsize": (12, 6),
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})

# ════════════════════════════════════════════════════════════════════════════
#  1.  METADATA PARSING
# ════════════════════════════════════════════════════════════════════════════

def load_all_metadata(data_dir: Path) -> list[dict]:
    """Return a list of (track_name, parsed_yaml) for every track."""
    tracks = []
    for track_dir in sorted(data_dir.iterdir()):
        meta_path = track_dir / "metadata.yaml"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = yaml.safe_load(f)
            tracks.append({"name": track_dir.name, "path": track_dir, "meta": meta})
    return tracks

# ════════════════════════════════════════════════════════════════════════════
#  2.  METADATA STATISTICS
# ════════════════════════════════════════════════════════════════════════════

def compute_metadata_stats(tracks):
    """Compute high-level statistics from metadata."""
    stems_per_track = {}
    inst_class_counter = Counter()
    midi_program_counter = Counter()
    rendered_counts = {"rendered": 0, "not_rendered": 0}
    drum_counts = {"drum": 0, "non_drum": 0}
    loudness_by_class = defaultdict(list)
    overall_gains = {}

    for t in tracks:
        meta = t["meta"]
        stems = meta.get("stems", {})
        stems_per_track[t["name"]] = len(stems)
        overall_gains[t["name"]] = meta.get("overall_gain", 0)

        for sid, sinfo in stems.items():
            inst_class = sinfo.get("inst_class", "Unknown")
            inst_class_counter[inst_class] += 1
            midi_program_counter[sinfo.get("midi_program_name", "Unknown")] += 1

            if sinfo.get("audio_rendered"):
                rendered_counts["rendered"] += 1
            else:
                rendered_counts["not_rendered"] += 1

            if sinfo.get("is_drum"):
                drum_counts["drum"] += 1
            else:
                drum_counts["non_drum"] += 1

            loudness = sinfo.get("integrated_loudness")
            if loudness is not None:
                loudness_by_class[inst_class].append(loudness)

    return {
        "stems_per_track": stems_per_track,
        "inst_class_counter": inst_class_counter,
        "midi_program_counter": midi_program_counter,
        "rendered_counts": rendered_counts,
        "drum_counts": drum_counts,
        "loudness_by_class": dict(loudness_by_class),
        "overall_gains": overall_gains,
    }

# ════════════════════════════════════════════════════════════════════════════
#  3.  MIDI ANALYSIS
# ════════════════════════════════════════════════════════════════════════════

def analyse_midi_file(midi_path: Path) -> dict:
    """Extract note count, pitch range, and duration from a MIDI file."""
    mid = mido.MidiFile(str(midi_path))
    notes = []
    total_time = 0
    for track in mid.tracks:
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                notes.append(msg.note)
        total_time = max(total_time, t)

    duration_sec = mid.length  # in seconds
    return {
        "note_count": len(notes),
        "pitch_min": min(notes) if notes else 0,
        "pitch_max": max(notes) if notes else 0,
        "duration_sec": duration_sec,
        "note_density": len(notes) / duration_sec if duration_sec > 0 else 0,
    }


def analyse_midi_for_track(track_path: Path) -> dict:
    """Analyse all per-stem MIDI files for one track."""
    midi_dir = track_path / "MIDI"
    results = {}
    if midi_dir.exists():
        for mf in sorted(midi_dir.glob("*.mid")):
            results[mf.stem] = analyse_midi_file(mf)
    return results

# ════════════════════════════════════════════════════════════════════════════
#  4.  AUDIO ANALYSIS
# ════════════════════════════════════════════════════════════════════════════

def get_audio_duration(flac_path: Path) -> float:
    """Return duration in seconds using soundfile (fast, no full decode)."""
    info = sf.info(str(flac_path))
    return info.duration


def load_audio_librosa(flac_path: Path, sr=22050, duration=None):
    """Load audio with librosa."""
    y, sr_out = librosa.load(str(flac_path), sr=sr, duration=duration)
    return y, sr_out

# ════════════════════════════════════════════════════════════════════════════
#  5.  VISUALIZATIONS
# ════════════════════════════════════════════════════════════════════════════

def save(fig, name):
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ saved  {path}")


# ── VIZ 1: Instrument class distribution ─────────────────────────────────
def viz_instrument_class(stats):
    counter = stats["inst_class_counter"]
    classes, counts = zip(*counter.most_common())
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("mako", len(classes))
    ax.barh(classes[::-1], counts[::-1], color=colors)
    ax.set_xlabel("Number of Stems")
    ax.set_title("Instrument Class Distribution Across All Tracks")
    for i, v in enumerate(counts[::-1]):
        ax.text(v + 0.2, i, str(v), va="center", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, "01_instrument_class_distribution")


# ── VIZ 2: Stems per track ───────────────────────────────────────────────
def viz_stems_per_track(stats):
    names = list(stats["stems_per_track"].keys())
    counts = list(stats["stems_per_track"].values())
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, counts, color=sns.color_palette("rocket", len(names)))
    ax.set_ylabel("Number of Stems")
    ax.set_title("Stems Per Track")
    ax.set_xticklabels(names, rotation=45, ha="right")
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                str(c), ha="center", fontweight="bold")
    fig.tight_layout()
    save(fig, "02_stems_per_track")


# ── VIZ 3: Loudness by instrument class (box plot) ──────────────────────
def viz_loudness_boxplot(stats):
    data = stats["loudness_by_class"]
    labels = sorted(data.keys(), key=lambda k: np.median(data[k]))
    values = [data[k] for k in labels]
    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(values, vert=False, patch_artist=True, labels=labels)
    colors = sns.color_palette("coolwarm", len(labels))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xlabel("Integrated Loudness (LUFS)")
    ax.set_title("Integrated Loudness Distribution by Instrument Class")
    fig.tight_layout()
    save(fig, "03_loudness_by_instrument_class")


# ── VIZ 4: Drum vs non-drum ─────────────────────────────────────────────
def viz_drum_ratio(stats):
    d = stats["drum_counts"]
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = ["#FF6B6B", "#4ECDC4"]
    wedges, texts, autotexts = ax.pie(
        [d["drum"], d["non_drum"]],
        labels=["Drum", "Non-Drum"],
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
        textprops={"fontsize": 13},
        explode=(0.05, 0),
    )
    for t in autotexts:
        t.set_fontweight("bold")
    ax.set_title("Drum vs. Non-Drum Stems")
    fig.tight_layout()
    save(fig, "04_drum_vs_nondrum")


# ── VIZ 5: MIDI program name frequency (top 15) ─────────────────────────
def viz_midi_programs(stats):
    counter = stats["midi_program_counter"]
    top = counter.most_common(15)
    names, counts = zip(*top)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = sns.color_palette("flare", len(names))
    ax.barh(names[::-1], counts[::-1], color=colors)
    ax.set_xlabel("Frequency")
    ax.set_title("Top 15 MIDI Program Names")
    for i, v in enumerate(counts[::-1]):
        ax.text(v + 0.15, i, str(v), va="center", fontweight="bold", fontsize=10)
    fig.tight_layout()
    save(fig, "05_midi_program_frequency")


# ── VIZ 6: Rendered vs not-rendered (stacked bar) ───────────────────────
def viz_rendered_status(tracks):
    track_names = []
    rendered = []
    not_rendered = []
    for t in tracks:
        stems = t["meta"].get("stems", {})
        r = sum(1 for s in stems.values() if s.get("audio_rendered"))
        nr = len(stems) - r
        track_names.append(t["name"])
        rendered.append(r)
        not_rendered.append(nr)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(track_names))
    ax.bar(x, rendered, label="Rendered", color="#2ECC71")
    ax.bar(x, not_rendered, bottom=rendered, label="Not Rendered", color="#E74C3C")
    ax.set_xticks(x)
    ax.set_xticklabels(track_names, rotation=45, ha="right")
    ax.set_ylabel("Number of Stems")
    ax.set_title("Audio Rendered vs. Not Rendered per Track")
    ax.legend()
    fig.tight_layout()
    save(fig, "06_rendered_vs_not_rendered")


# ── VIZ 7: Overall gain per track ────────────────────────────────────────
def viz_overall_gain(stats):
    names = list(stats["overall_gains"].keys())
    gains = list(stats["overall_gains"].values())
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(names, gains, marker="o", linewidth=2, color="#9B59B6", markersize=8)
    ax.fill_between(names, gains, alpha=0.15, color="#9B59B6")
    ax.set_ylabel("Overall Gain")
    ax.set_title("Overall Gain per Track")
    ax.set_xticklabels(names, rotation=45, ha="right")
    fig.tight_layout()
    save(fig, "07_overall_gain_per_track")


# ── VIZ 8: MIDI note count per stem (Track00001) ────────────────────────
def viz_midi_note_counts(midi_results, track_name="Track00001"):
    if track_name not in midi_results:
        return
    data = midi_results[track_name]
    stems = list(data.keys())
    counts = [data[s]["note_count"] for s in stems]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("crest", len(stems))
    ax.bar(stems, counts, color=colors)
    ax.set_ylabel("Note Count")
    ax.set_title(f"MIDI Note Count per Stem — {track_name}")
    for i, (s, c) in enumerate(zip(stems, counts)):
        ax.text(i, c + max(counts)*0.01, str(c), ha="center", fontweight="bold", fontsize=9)
    fig.tight_layout()
    save(fig, "08_midi_note_counts")


# ── VIZ 9: Pitch range per stem (Track00001) ────────────────────────────
def viz_pitch_range(midi_results, track_name="Track00001"):
    if track_name not in midi_results:
        return
    data = midi_results[track_name]
    stems = list(data.keys())
    pmins = [data[s]["pitch_min"] for s in stems]
    pmaxs = [data[s]["pitch_max"] for s in stems]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (s, lo, hi) in enumerate(zip(stems, pmins, pmaxs)):
        ax.plot([lo, hi], [i, i], linewidth=4, solid_capstyle="round")
        ax.scatter([lo, hi], [i, i], zorder=5, s=40)
    ax.set_yticks(range(len(stems)))
    ax.set_yticklabels(stems)
    ax.set_xlabel("MIDI Note Number")
    ax.set_title(f"Pitch Range per Stem — {track_name}")
    fig.tight_layout()
    save(fig, "09_pitch_range_per_stem")


# ── VIZ 10: Waveform of Track00001 mix ──────────────────────────────────
def viz_waveform(track_path: Path, track_name="Track00001"):
    mix_path = track_path / "mix.flac"
    if not mix_path.exists():
        return
    y, sr = load_audio_librosa(mix_path, duration=60)  # first 60s
    fig, ax = plt.subplots(figsize=(14, 4))
    t = np.linspace(0, len(y) / sr, len(y))
    ax.plot(t, y, linewidth=0.3, color="#3498DB")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Waveform — {track_name} Mix (first 60 s)")
    fig.tight_layout()
    save(fig, "10_waveform_mix")


# ── VIZ 11: Mel spectrogram of Track00001 mix ───────────────────────────
def viz_mel_spectrogram(track_path: Path, track_name="Track00001"):
    mix_path = track_path / "mix.flac"
    if not mix_path.exists():
        return
    y, sr = load_audio_librosa(mix_path, duration=60)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    fig, ax = plt.subplots(figsize=(14, 5))
    img = librosa.display.specshow(S_dB, sr=sr, x_axis="time", y_axis="mel",
                                   ax=ax, cmap="magma")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(f"Mel Spectrogram — {track_name} Mix (first 60 s)")
    fig.tight_layout()
    save(fig, "11_mel_spectrogram_mix")


# ── VIZ 12: RMS energy across stems (Track00001) ────────────────────────
def viz_rms_energy(track_path: Path, track_name="Track00001"):
    stems_dir = track_path / "stems"
    if not stems_dir.exists():
        return
    stem_names = []
    rms_vals = []
    for f in sorted(stems_dir.glob("*.flac")):
        y, sr = load_audio_librosa(f, duration=60)
        rms = np.sqrt(np.mean(y**2))
        stem_names.append(f.stem)
        rms_vals.append(rms)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("viridis", len(stem_names))
    bars = ax.bar(stem_names, rms_vals, color=colors)
    ax.set_ylabel("RMS Energy")
    ax.set_title(f"RMS Energy per Stem — {track_name} (first 60 s)")
    fig.tight_layout()
    save(fig, "12_rms_energy_per_stem")


# ── VIZ 13: Delta Mel Spectrogram (Track00001) ──────────────────────────
def viz_delta_mel_spectrogram(track_path: Path, track_name="Track00001"):
    mix_path = track_path / "mix.flac"
    if not mix_path.exists():
        return
    y, sr = load_audio_librosa(mix_path, duration=60)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    delta = librosa.feature.delta(S_dB)
    fig, ax = plt.subplots(figsize=(14, 5))
    img = librosa.display.specshow(delta, sr=sr, x_axis="time", y_axis="mel",
                                   ax=ax, cmap="coolwarm")
    fig.colorbar(img, ax=ax, format="%+2.0f")
    ax.set_title(f"Delta Mel Spectrogram — {track_name} Mix (first 60 s)")
    fig.tight_layout()
    save(fig, "13_delta_mel_spectrogram")


# ── VIZ 14: Delta-Delta Mel Spectrogram (Track00001) ────────────────────
def viz_delta2_mel_spectrogram(track_path: Path, track_name="Track00001"):
    mix_path = track_path / "mix.flac"
    if not mix_path.exists():
        return
    y, sr = load_audio_librosa(mix_path, duration=60)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    delta2 = librosa.feature.delta(S_dB, order=2)
    fig, ax = plt.subplots(figsize=(14, 5))
    img = librosa.display.specshow(delta2, sr=sr, x_axis="time", y_axis="mel",
                                   ax=ax, cmap="PiYG")
    fig.colorbar(img, ax=ax, format="%+2.0f")
    ax.set_title(f"Delta-Delta (Δ²) Mel Spectrogram — {track_name} Mix (first 60 s)")
    fig.tight_layout()
    save(fig, "14_delta2_mel_spectrogram")


# ── VIZ 15: STFT Spectrogram (Track00001) ────────────────────────────────
def viz_stft_spectrogram(track_path: Path, track_name="Track00001"):
    mix_path = track_path / "mix.flac"
    if not mix_path.exists():
        return
    y, sr = load_audio_librosa(mix_path, duration=60)
    D = librosa.stft(y)
    D_dB = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    fig, ax = plt.subplots(figsize=(14, 5))
    img = librosa.display.specshow(D_dB, sr=sr, x_axis="time", y_axis="log",
                                   ax=ax, cmap="inferno")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(f"STFT Spectrogram (log-freq) — {track_name} Mix (first 60 s)")
    fig.tight_layout()
    save(fig, "15_stft_spectrogram")


# ── VIZ 16: FFT Magnitude Spectrum (Track00001) ─────────────────────────
def viz_fft_spectrum(track_path: Path, track_name="Track00001"):
    mix_path = track_path / "mix.flac"
    if not mix_path.exists():
        return
    y, sr = load_audio_librosa(mix_path, duration=30)  # 30s for FFT
    N = len(y)
    yf = fft(y)
    xf = fftfreq(N, 1.0 / sr)
    # Only positive frequencies up to 10 kHz
    mask = (xf >= 0) & (xf <= 10000)
    magnitude_db = 20 * np.log10(np.abs(yf[mask]) + 1e-10)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(xf[mask], magnitude_db, linewidth=0.4, color="#E74C3C", alpha=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(f"FFT Magnitude Spectrum — {track_name} Mix (first 30 s, 0–10 kHz)")
    ax.set_xlim(0, 10000)
    fig.tight_layout()
    save(fig, "16_fft_magnitude_spectrum")

# ════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  Slakh2100 Subset — High-Level Data Analysis")
    print("=" * 65)

    # ── Load metadata ────────────────────────────────────────────────────
    print("\n▸ Loading metadata …")
    tracks = load_all_metadata(DATA_DIR)
    print(f"  Found {len(tracks)} tracks: {[t['name'] for t in tracks]}")

    # ── Compute statistics ───────────────────────────────────────────────
    print("\n▸ Computing metadata statistics …")
    stats = compute_metadata_stats(tracks)

    total_stems = sum(stats["stems_per_track"].values())
    print(f"  Total stems across all tracks : {total_stems}")
    print(f"  Stems per track               : {dict(stats['stems_per_track'])}")
    print(f"  Unique instrument classes     : {len(stats['inst_class_counter'])}")
    print(f"  Instrument class counts       : {dict(stats['inst_class_counter'].most_common())}")
    print(f"  Rendered / Not-rendered       : {stats['rendered_counts']}")
    print(f"  Drum / Non-drum               : {stats['drum_counts']}")
    print(f"  Overall gains                 : {stats['overall_gains']}")

    # ── MIDI analysis ────────────────────────────────────────────────────
    print("\n▸ Analyzing MIDI files …")
    midi_results = {}
    for t in tracks:
        midi_results[t["name"]] = analyse_midi_for_track(t["path"])
        n_stems = len(midi_results[t["name"]])
        total_notes = sum(r["note_count"] for r in midi_results[t["name"]].values())
        dur = max((r["duration_sec"] for r in midi_results[t["name"]].values()), default=0)
        print(f"  {t['name']}: {n_stems} MIDI stems, {total_notes} notes, {dur:.1f}s duration")

    # ── Audio durations ──────────────────────────────────────────────────
    print("\n▸ Reading audio durations …")
    for t in tracks:
        mix_path = t["path"] / "mix.flac"
        if mix_path.exists():
            dur = get_audio_duration(mix_path)
            print(f"  {t['name']} mix.flac : {dur:.1f}s")

    # ── Generate visualizations ──────────────────────────────────────────
    print(f"\n▸ Generating visualizations → {OUTPUT_DIR}")

    viz_instrument_class(stats)
    viz_stems_per_track(stats)
    viz_loudness_boxplot(stats)
    viz_drum_ratio(stats)
    viz_midi_programs(stats)
    viz_rendered_status(tracks)
    viz_overall_gain(stats)
    viz_midi_note_counts(midi_results)
    viz_pitch_range(midi_results)

    # Audio-based visualizations (Track00001)
    track1_path = tracks[0]["path"]
    print("\n▸ Audio analysis (Track00001 — may take a moment) …")
    viz_waveform(track1_path)
    viz_mel_spectrogram(track1_path)
    viz_rms_energy(track1_path)

    print("\n▸ Spectral analysis (delta, STFT, FFT) …")
    viz_delta_mel_spectrogram(track1_path)
    viz_delta2_mel_spectrogram(track1_path)
    viz_stft_spectrogram(track1_path)
    viz_fft_spectrum(track1_path)

    print("\n" + "=" * 65)
    print("  ✅  Done!  All outputs saved to:", OUTPUT_DIR)
    print("=" * 65)


if __name__ == "__main__":
    main()
