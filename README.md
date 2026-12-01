# change-voice

Batch video voice replacement pipeline powered by `huuan26/VieNeu-TTS` (v3 Turbo), designed for short Vietnamese educational and explainer videos (40-50s) with hard-coded subtitles and animations.

## Pipeline Overview

1. Extract audio (`ffmpeg`): 16 kHz mono WAV for ASR and 48 kHz stereo WAV for optional stem separation.
2. Optional background separation (`--keep-bg`): Demucs `htdemucs` (`vocals` / `no_vocals`).
3. Word-level ASR (`faster-whisper` `large-v3` on CUDA, `small` int8 fallback on CPU) with VAD.
4. Sentence segmentation (4-15s cues) exported to `work/<stem>/transcript.srt` for optional manual edits.
5. Math and symbol text normalization via editable YAML (`config/normalize_vi_math.yaml`), applied only to TTS input.
6. Speech synthesis via `VieNeu-TTS` v3 Turbo (preset voice default `Hải Đăng`, or instant voice cloning via `--ref-audio`) with per-cue caching and abnormal-duration retry.
7. Hybrid timeline alignment: anchor at original cue start -> borrow trailing silence -> time-stretch up to 1.15x (`pyrubberband`, fallback `ffmpeg atempo`) -> shift subsequent cue with warning.
8. Loudness normalization (`-16 LUFS`, `-1 dBTP`), optional ducked background mixing, and video muxing (`-c:v copy`, or content-end freeze up to `+2.0s` when voice overflows).

## Installation

Local CPU development:

```bash
uv sync --group dev
uv run change-voice check
```

Google Colab GPU:

Open `notebooks/colab_change_voice.ipynb` and run the cells sequentially.

## CLI Usage

```bash
# Check environment (ffmpeg, rubberband, CUDA, VieNeu)
change-voice check

# List built-in preset voices
change-voice voices

# Two-phase workflow (recommended when manual SRT review is needed)
change-voice transcribe --root /content/drive/MyDrive/change-voice
change-voice dub --root /content/drive/MyDrive/change-voice --voice "Hải Đăng"

# Single-phase workflow
change-voice run --root /content/drive/MyDrive/change-voice --voice "Hải Đăng"

# Voice cloning + preserve background music
change-voice run --root /content/drive/MyDrive/change-voice --ref-audio voices/my_voice.wav --keep-bg
```

## Workspace Layout

```
<root>/
  input/          # Source videos (*.mp4, *.mov, *.mkv, *.webm)
  work/<stem>/    # Intermediate WAVs, words.json, transcript.srt, cached clips, state.json
  output/         # <stem>.mp4, <stem>.report.json, <stem>.dub.srt
  voices/         # Optional 3-8s reference audio clips for cloning
```

## Development Checks

```bash
uv run pytest
uv run ruff check src tests
uv run mypy src
```
