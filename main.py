import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm


def extract_frames(video_path: Path, stills_dir: Path) -> None:
    if any(stills_dir.iterdir()) if stills_dir.exists() else False:
        print("  [skip] stills/ already populated")
        return

    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError(
            "ffmpeg not found on PATH. Please install ffmpeg and try again."
        )

    stills_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", "fps=1",
        "-q:v", "2",
        str(stills_dir / "%04d.jpg"),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    count = len(list(stills_dir.glob("*.jpg")))
    print(f"  extracted {count} frames")


def compute_embeddings(stills_dir: Path, cache_path: Path, batch_size: int) -> dict:
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    cached: dict = {}
    if cache_path.exists():
        try:
            data = np.load(str(cache_path))
            cached = {k: data[k] for k in data.files}
        except Exception:
            print("  [warn] embeddings.npz corrupt, recomputing all")
            cached = {}

    frame_paths = sorted(stills_dir.glob("*.jpg"))
    pending = [p for p in frame_paths if p.stem not in cached]

    if not pending:
        print("  [skip] all embeddings already cached")
        return cached

    device_str = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    device = torch.device(device_str)
    print(f"  using device: {device_str}")

    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").to(device)
    model.eval()

    with torch.no_grad():
        for i in tqdm(range(0, len(pending), batch_size), desc="  embeddings"):
            batch_paths = pending[i : i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt").to(device)
            outputs = model(**inputs)
            cls_tokens = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            for path, emb in zip(batch_paths, cls_tokens):
                cached[path.stem] = emb

    np.savez(str(cache_path), **cached)
    print(f"  cached {len(cached)} embeddings total")
    return cached


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def deduplicate_frames(
    stills_dir: Path, uniq_dir: Path, embeddings: dict, threshold: float
) -> None:
    if uniq_dir.exists() and any(uniq_dir.iterdir()):
        print("  [skip] uniq/ already populated")
        return

    uniq_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = sorted(stills_dir.glob("*.jpg"))

    if not frame_paths:
        print("  [warn] no frames to deduplicate")
        return

    kept = 0
    last_kept_emb: np.ndarray | None = None

    for path in tqdm(frame_paths, desc="  dedup"):
        stem = path.stem
        if stem not in embeddings:
            continue
        emb = embeddings[stem]

        if last_kept_emb is None:
            shutil.copy2(path, uniq_dir / path.name)
            last_kept_emb = emb
            kept += 1
            continue

        sim = _cosine_similarity(emb, last_kept_emb)
        if sim < threshold:
            shutil.copy2(path, uniq_dir / path.name)
            last_kept_emb = emb
            kept += 1

    if kept == 0:
        print("  [warn] all frames were deduplicated; text/ will be empty")
    else:
        print(f"  kept {kept} / {len(frame_paths)} frames")


def extract_text(uniq_dir: Path, text_dir: Path) -> None:
    from paddleocr import PaddleOCR  # lazy import

    text_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = sorted(uniq_dir.glob("*.jpg"))

    if not frame_paths:
        print("  no frames to process")
        return

    pending = [p for p in frame_paths if not (text_dir / f"{p.stem}.txt").exists()]
    if not pending:
        print("  [skip] all frames already processed")
        return

    ocr = PaddleOCR(ocr_version="PP-OCRv5")

    found = 0
    for path in tqdm(pending, desc="  OCR"):
        result = ocr.predict(str(path))
        if not result:
            continue
        res = result[0]
        texts = [t.strip() for t in res["rec_texts"] if t.strip()]
        if texts:
            shutil.copy2(path, text_dir / path.name)
            (text_dir / f"{path.stem}.txt").write_text("\n".join(texts))
            found += 1

    print(f"  found text in {found} / {len(pending)} frames")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract text-bearing frames from a video file."
    )
    parser.add_argument("video_path", type=Path, help="Path to input video file")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Cosine similarity cutoff for deduplication (default: 0.50)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="DINOv2 inference batch size (default: 32)",
    )
    args = parser.parse_args()

    video_path: Path = args.video_path.resolve()
    if not video_path.exists():
        print(f"Error: video file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    base_dir = video_path.parent / video_path.stem
    stills_dir = base_dir / "stills"
    embeddings_path = base_dir / "embeddings.npz"
    uniq_dir = base_dir / "uniq"
    text_dir = base_dir / "text"

    base_dir.mkdir(parents=True, exist_ok=True)

    print("[Step 1/4] Extracting frames...")
    extract_frames(video_path, stills_dir)

    print("[Step 2/4] Computing DINOv2 embeddings...")
    embeddings = compute_embeddings(stills_dir, embeddings_path, args.batch_size)

    print("[Step 3/4] Deduplicating frames...")
    deduplicate_frames(stills_dir, uniq_dir, embeddings, args.threshold)

    print("[Step 4/4] Extracting text with OCR...")
    extract_text(uniq_dir, text_dir)

    print("Done.")


if __name__ == "__main__":
    main()
