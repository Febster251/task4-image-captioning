# Task 4: Image Captioning (CNN + NLP)

Nextbridge Summer Internship 2026 — AI / Machine Learning Track

An image captioning system combining a frozen ResNet50 CNN encoder with an LSTM decoder,
served via a FastAPI endpoint and packaged in a Docker container.

## Environment Setup & Running Training

```bash
uv sync
```

Place the Flickr8k dataset under `data/Images/` (image files) and `data/captions.txt`
(captions), then run the full training pipeline:

```bash
python main.py
```

This runs Steps 1–6 end to end: dataset loading and splitting, vocabulary/caption
preprocessing, ResNet50 feature extraction and caching, decoder training with teacher
forcing, and evaluation. Trained artifacts (`decoder_best.pt`, `vocab.json`,
`config.json`) are saved to `models/`.

## Docker: Build and Run

Build the image locally:
```bash
docker build -t image-captioning-api .
```

Run the container:
```bash
docker run -p 8000:8000 image-captioning-api
```

Or pull the pre-built image instead of building it:
```bash
docker pull ghcr.io/febster251/image-captioning-api:latest
docker run -p 8000:8000 ghcr.io/febster251/image-captioning-api:latest
```

Note: on first run, the container downloads ResNet50's pretrained weights (~98MB),
which takes 30-60 seconds. Wait for `Application startup complete` in the logs before
sending requests.

## API Usage

Once running (locally or in Docker), the API is available at `http://127.0.0.1:8000`.

**Swagger UI:** open `http://127.0.0.1:8000/docs`, expand `POST /caption`, click
"Try it out," upload an image, click "Execute."

**curl (Windows PowerShell — use `curl.exe`, not the built-in `curl` alias):**
```bash
curl.exe -X POST "http://127.0.0.1:8000/caption" -F "file=@test_images/sample.jpg"
```

**curl (macOS/Linux):**
```bash
curl -X POST "http://127.0.0.1:8000/caption" \
  -F "file=@test_images/sample.jpg"
```

**Example response:**
```json
{"caption":"a woman is standing on a rock overlooking a large rock formation"}
```

## Final BLEU Scores

Evaluated on the held-out test set (810 images):

| Metric | Score |
|---|---|
| BLEU-1 | 0.570 |
| BLEU-2 | 0.380 |
| BLEU-3 | 0.237 |
| BLEU-4 | 0.153 |

## Example Captions

**Good:**
- Generated: *"a man in a wetsuit is surfing"*
  Reference: *"A lone surfer on a white surfboard atop a huge wave in the ocean."*
- Generated: *"a dog jumps over a hurdle"*
  Reference: *"A black and white dog jumps over a hurdle."*

**Poor:**
- Generated: *"two girls are standing together"*
  Reference: *"A lady wearing a red dress is playing a bagpipe."*

## Architecture

- **Encoder:** ResNet50 (frozen, ImageNet pretrained) → 2048-dim feature vector
- **Decoder:** Single-layer LSTM (embedding_dim=256, hidden_dim=512), image feature
  projected into the initial hidden state, trained with teacher forcing
- **Vocabulary:** 7,990 tokens, built from training captions only, no frequency filtering
- **Dataset:** Flickr8k — 6,472 train / 809 val / 810 test images (image-level split)

## Project Structure

```
task4-image-captioning/
├── main.py              # full pipeline: Steps 1-6
├── config.py             # paths and hyperparameters
├── src/                   # training-side logic
├── app/                   # FastAPI serving logic
├── models/                # trained artifacts (gitignored)
├── Dockerfile
└── requirements.txt
```