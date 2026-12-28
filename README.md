# clue-transcription

RunPod Serverless worker: **Whisper large-v3-turbo** (faster-whisper), tuned for speed.

## Deploy on RunPod (Docker Registry — recommended)

GitHub Import is unreliable (handler scanner). Use Docker instead:

1. Wait for GitHub Action **Build and push worker image** to finish (Actions tab).
2. Make the package public: GitHub → Packages → `clue-transcription` → Package settings → Change visibility → Public.
3. RunPod → Serverless → **New Endpoint** → **Import from Docker Registry** (NOT GitHub).
4. Image:
   ```
   ghcr.io/zaanyk/clue-transcription:latest
   ```
   For an update use the commit tag (`:<first 7 characters of the commit>`), not `:latest`: a worker
   that already has `:latest` may keep the old image, and the previous tag is the way back.
5. Type: **Queue**, GPU 16GB+ (better 24GB), disk ≥ 20GB → Deploy.
6. For stable latency set **Min workers = 1** (avoids cold start).

## Speed defaults

| Setting | Default |
|--------|---------|
| Model | `large-v3-turbo` |
| Beam size | `1` |
| VAD | on (skips silence) |
| `condition_on_previous_text` | `false` |
| Batch size | `16` (`WHISPER_BATCH_SIZE=1` = one piece after another, as before) |

The model is baked into the image and loaded when the worker starts, before it takes a job.
A batched result is split into one line per sentence; if it repeats itself or fails, the
recording is transcribed sequentially.

The result has a `timings` object (seconds): `download`, `model`, `transcribe`.

`requirements.txt` lists the exact versions of the image that works in production (August 2026).
Update them on purpose, not by accident: a newer `av` has already broken `faster-whisper` 1.2.1.

Override via job `input` or container env: `WHISPER_MODEL`, `WHISPER_BEAM_SIZE`, `WHISPER_COMPUTE_TYPE`, `WHISPER_BATCH_SIZE`.

## Local image (optional)

```bash
docker build --platform linux/amd64 -t ghcr.io/zaanyk/clue-transcription:latest .
docker push ghcr.io/zaanyk/clue-transcription:latest
```

## Keeping the endpoint on

RunPod cuts the workers of an endpoint without requests for 3 days and switches it off after 7.
The backend sends `{"input": {"warmup": true}}` every two days; the worker answers at once.

## Request format

```json
{
  "input": {
    "audio_url": "https://example.com/call.mp3",
    "language": "uk",
    "model": "large-v3-turbo",
    "beam_size": 1
  }
}
```

Or `audio_base64` instead of `audio_url`. For quality-first runs, pass `"model": "large-v3"` and `"beam_size": 5`.
