# video-text-extractor

Extracts text-bearing frames from a video file via a 4-step pipeline:

1. **Frame extraction** — 1 fps JPEGs via ffmpeg
2. **DINOv2 embeddings** — visual embeddings cached to disk
3. **Deduplication** — cosine similarity against last kept frame
4. **OCR** — PaddleOCR PP-OCRv5 on deduplicated frames

Each step is resumable; re-running skips completed steps automatically.

## Requirements

- [uv](https://github.com/astral-sh/uv)
- ffmpeg on PATH

## Usage

```
uv run main.py <video_path> [--threshold 0.50] [--batch-size 32]
```

| Argument | Default | Description |
|---|---|---|
| `video_path` | — | Path to input video file |
| `--threshold` | `0.50` | Cosine similarity cutoff for dedup. Lower = fewer frames kept (scene-change level). Higher = keep more frames. |
| `--batch-size` | `32` | DINOv2 inference batch size |

## Output

For a video at `/path/to/video.mp4`, outputs go to `/path/to/video/`:

```
/path/to/video/
  stills/         ← 1fps JPEGs (0001.jpg, 0002.jpg, ...)
  embeddings.npz  ← DINOv2 embedding cache
  uniq/           ← deduplicated frames
  text/           ← frames containing text + matching .txt files
```

## Example

```bash
uv sync
uv run main.py ./recording.mp4

# Re-run dedup + OCR with a different threshold (stills + embeddings are reused)
rm -rf ./recording/uniq ./recording/text
uv run main.py ./recording.mp4 --threshold 0.75
```

## Models

- **Embeddings**: [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base) (downloaded from HuggingFace on first run)
- **OCR**: PaddleOCR PP-OCRv5 server model (downloaded on first run to `~/.paddlex/`)

Device selection for embeddings: CUDA → MPS → CPU.
