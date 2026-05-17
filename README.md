---
title: HeartMuLa
emoji: 🐨
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.11.0
python_version: '3.10'
app_file: app.py
pinned: false
license: apache-2.0
short_description: HeartMuLa music generation demo for Hugging Face ZeroGPU
---

# HeartMuLa — Lyrics-Conditioned Music Generation

**HeartMuLa** generates music from lyrics and style tags using a two-stage neural architecture running on Hugging Face ZeroGPU.

## How it works

1. Write your lyrics in `[Verse]` / `[Chorus]` / `[Bridge]` format
2. Select genre, vocal gender, mood, instruments, and style from the tag panel (or type tags manually)
3. Click **Generate Music**

First generation takes longer because the model is compiled on first use (AoTI).

## Architecture

| Component | Role |
|---|---|
| **HeartMuLa** (3B) | Autoregressive transformer (Llama 3.2) — generates discrete audio token frames at 80 ms/frame |
| **HeartCodec** | Residual VQ + Flow Matching decoder — converts token frames to 48 kHz audio |

## Running locally

```bash
pip install -r requirements.txt
python app.py
```

`ffmpeg` must be on `PATH` for non-WAV formats (see `packages.txt`).

## Key environment variables

| Variable | Default | Purpose |
|---|---|---|
| `HEARTMULA_VERSION` | `3B` | Model size |
| `HEARTMULA_MODEL_DIR` | `/data/.huggingface/heartmula_models` | Local model cache path |
| `HEARTMULA_ENABLE_FLASH_ATTN` | `1` | Enable Flash Attention 3 |
| `HEARTMULA_ENABLE_AOTI` | `1` | Enable AoTI compilation |
| `HEARTMULA_GPU_DURATION_SECONDS` | `300` | ZeroGPU budget for inference |
| `HEARTMULA_MAX_DURATION_SECONDS` | `180` | Max audio length the UI allows |

## heartlib standalone

```bash
cd heartlib
pip install -e .
python examples/run_music_generation.py \
  --model_path /path/to/model_dir \
  --lyrics assets/lyrics.txt \
  --tags assets/tags.txt \
  --save_path output.wav
```
