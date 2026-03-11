# Slakh2100 Data Analysis — Walkthrough

## What Was Done

Analyzed a 10-track subset of the **Slakh2100** dataset at `d:\Projects\.AudioAnalysis\DATA\`. Created [analyse_slakh.py](file:///d:/Projects/.AudioAnalysis/src/analyse/analyse_slakh.py) which produces **16 publication-quality visualizations** across three domains:

### Metadata Analysis (Viz 1–7)
- Instrument class distribution, stems per track, loudness box plots, drum/non-drum ratio, MIDI program frequency, rendered vs. not-rendered, overall gain

### MIDI Analysis (Viz 8–9)
- Note counts per stem, pitch range per stem (Track00001)

### Audio & Spectral Analysis (Viz 10–16)
- Waveform, Mel spectrogram, RMS energy, **delta Mel spectrogram**, **delta-delta (Δ²) Mel spectrogram**, **STFT spectrogram (log-freq)**, **FFT magnitude spectrum**

---

## Key Findings

| Metric | Value |
|---|---|
| Tracks | 10 (`Track00001`–`Track00010`) |
| Total stems | ~103 across all tracks |
| Stems per track | 7–15 |
| Unique instrument classes | 16 (Guitar most common) |
| Drum stems | ~10% of all stems |
| Rendered stems | ~93% (7 stems not rendered) |
| Track durations | ~130–290 seconds |

---

## Sample Outputs

All 16 PNGs saved to `d:\Projects\.AudioAnalysis\output\`.

````carousel
![Instrument class distribution](C:/Users/VARUN/.gemini/antigravity/brain/cf1b6c23-2b46-45d0-bb54-511007aeccbf/01_instrument_class_distribution.png)
<!-- slide -->
![Waveform — Track00001 mix](C:/Users/VARUN/.gemini/antigravity/brain/cf1b6c23-2b46-45d0-bb54-511007aeccbf/10_waveform_mix.png)
<!-- slide -->
![Mel Spectrogram — Track00001](C:/Users/VARUN/.gemini/antigravity/brain/cf1b6c23-2b46-45d0-bb54-511007aeccbf/11_mel_spectrogram_mix.png)
<!-- slide -->
![Delta Mel Spectrogram — Track00001](C:/Users/VARUN/.gemini/antigravity/brain/cf1b6c23-2b46-45d0-bb54-511007aeccbf/13_delta_mel_spectrogram.png)
<!-- slide -->
![STFT Spectrogram (log-freq) — Track00001](C:/Users/VARUN/.gemini/antigravity/brain/cf1b6c23-2b46-45d0-bb54-511007aeccbf/15_stft_spectrogram.png)
<!-- slide -->
![FFT Magnitude Spectrum — Track00001](C:/Users/VARUN/.gemini/antigravity/brain/cf1b6c23-2b46-45d0-bb54-511007aeccbf/16_fft_magnitude_spectrum.png)
````

## Verification

- ✅ Script ran with `venv` Python — exit code 0
- ✅ All 16 PNGs generated in `output/`
- ✅ Summary statistics printed to stdout
