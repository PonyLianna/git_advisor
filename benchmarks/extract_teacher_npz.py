"""Offline Teacher/Student Embedding Extractor for Gate 2 (`teacher_train.npz` + `heldout_eval.npz`).

Reads the leak-free JSONL files exported by `benchmarks/space_bridge_probe.py --dump-texts <dir>`
and produces matched float32 `.npz` files for any backend:
  - `--backend hf`:     HuggingFace `transformers` + `torch` (auto CUDA/MPS/CPU, supports separate
                        small `--x-model` student and large `--y-model` teacher, e.g. Qwen2.5-Coder)
  - `--backend ollama`: Local Ollama `/api/embed` endpoint
  - `--backend hashed`: Zero-GPU pure-NumPy word+char-ngram baseline (for instant pipeline testing)

Usage (GPU / Colab / local HuggingFace):
    python benchmarks/extract_teacher_npz.py \
        --texts-dir .benchmark_cache/polyglot_texts \
        --backend hf \
        --x-model BAAI/bge-small-en-v1.5 \
        --y-model Qwen/Qwen2.5-Coder-7B \
        --out-train .benchmark_cache/teacher_train.npz \
        --out-eval .benchmark_cache/heldout_eval.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from git_advisor.advisor.grounding import sanitize_intent_text
from git_advisor.advisor.space_bridge import encode_file_structural, encode_intent_hashed


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _encode_hf(texts: list[str], model_name: str, *, batch_size: int = 64, max_length: int = 160) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    # Deduplicate identical strings so multi-file commits only run one forward pass per unique text
    unique_texts: list[str] = []
    index_by_text: dict[str, int] = {}
    inverse_idx: list[int] = []
    for t in texts:
        idx = index_by_text.get(t)
        if idx is None:
            idx = len(unique_texts)
            index_by_text[t] = idx
            unique_texts.append(t)
        inverse_idx.append(idx)

    device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
    print(f"  [HF] Loading {model_name} on {device} ({dtype}) for {len(unique_texts)} unique texts ({len(texts)} total)...")
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True).to(device)
    model.eval()

    # Sort unique texts by length for tight dynamic padding (2-3x faster on CPU!)
    order = sorted(range(len(unique_texts)), key=lambda i: len(unique_texts[i]))
    sorted_unique = [unique_texts[i] for i in order]

    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(sorted_unique), batch_size):
            batch = sorted_unique[start:start + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            out = model(**enc)
            hidden = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            chunks.append(pooled.cpu().numpy().astype(np.float32))
            done = min(start + batch_size, len(sorted_unique))
            if (start // batch_size) % 10 == 0 or done == len(sorted_unique):
                print(f"    encoded {done}/{len(sorted_unique)} unique ({time.perf_counter() - t0:.1f}s)")
    sorted_vecs = np.vstack(chunks) if chunks else np.zeros((0, 1), dtype=np.float32)
    unique_vecs = np.empty_like(sorted_vecs)
    for pos, orig_i in enumerate(order):
        unique_vecs[orig_i] = sorted_vecs[pos]
    return unique_vecs[np.asarray(inverse_idx, dtype=np.int64)]


def _encode_ollama(texts: list[str], model_name: str, *, host: str = "http://127.0.0.1:11434", batch_size: int = 32) -> np.ndarray:
    import httpx

    print(f"  [Ollama] Encoding {len(texts)} texts with {model_name} via {host}...")
    chunks: list[np.ndarray] = []
    with httpx.Client(timeout=120.0) as client:
        for start in range(0, len(texts), batch_size):
            batch = [t[:2000] for t in texts[start:start + batch_size]]
            resp = client.post(f"{host.rstrip('/')}/api/embed", json={"model": model_name, "input": batch})
            resp.raise_for_status()
            arr = np.asarray(resp.json()["embeddings"], dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            chunks.append(arr / np.maximum(norms, 1e-8))
    return np.vstack(chunks) if chunks else np.zeros((0, 1), dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract matched teacher_train.npz and heldout_eval.npz embeddings.")
    parser.add_argument("--texts-dir", type=Path, required=True, help="Directory produced by space_bridge_probe.py --dump-texts.")
    parser.add_argument("--backend", choices=("hashed", "hf", "ollama"), default="hashed")
    parser.add_argument("--x-model", type=str, default="BAAI/bge-small-en-v1.5", help="Intent/issue encoder (small fast student).")
    parser.add_argument("--y-model", type=str, default="", help="Code/file encoder (defaults to --x-model; set larger teacher e.g. Qwen/Qwen2.5-Coder-7B).")
    parser.add_argument("--dim", type=int, default=384, help="Embedding dimension for --backend hashed.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--ollama-host", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--out-train", type=Path, required=True)
    parser.add_argument("--out-eval", type=Path, required=True)
    args = parser.parse_args(argv)

    y_model = args.y_model or args.x_model
    train_rows = _load_jsonl(args.texts_dir / "train_anchors.jsonl")
    eval_queries = _load_jsonl(args.texts_dir / "eval_queries.jsonl")
    eval_files = _load_jsonl(args.texts_dir / "eval_files.jsonl")

    print(f"Loaded texts: {len(train_rows)} train pairs, {len(eval_queries)} eval queries, {len(eval_files)} eval files")

    if args.backend == "hashed":
        x_tr = np.stack([encode_intent_hashed(r["intent_text"], dim=args.dim) for r in train_rows]).astype(np.float32)
        y_tr = np.stack([
            encode_file_structural(r["file"], peer_paths=r.get("peers", ()), subject_hints=r.get("hints", ()), dim=args.dim)
            for r in train_rows
        ]).astype(np.float32)
        q_ev = np.stack([encode_intent_hashed(q["intent_text"], dim=args.dim) for q in eval_queries]).astype(np.float32)
        f_ev = np.stack([
            encode_file_structural(f["path"], peer_paths=f.get("peers", ()), subject_hints=f.get("hints", ()), dim=args.dim)
            for f in eval_files
        ]).astype(np.float32)
    elif args.backend == "hf":
        x_all = _encode_hf(
            [sanitize_intent_text(r["intent_text"])[:1500] for r in train_rows]
            + [sanitize_intent_text(q["intent_text"])[:1500] for q in eval_queries],
            args.x_model, batch_size=args.batch_size, max_length=args.max_length,
        )
        x_tr, q_ev = x_all[:len(train_rows)], x_all[len(train_rows):]
        y_all = _encode_hf(
            [r["file_text"] for r in train_rows] + [f["file_text"] for f in eval_files],
            y_model, batch_size=args.batch_size, max_length=args.max_length,
        )
        y_tr, f_ev = y_all[:len(train_rows)], y_all[len(train_rows):]
    else:
        x_all = _encode_ollama(
            [r["intent_text"] for r in train_rows] + [q["intent_text"] for q in eval_queries],
            args.x_model, host=args.ollama_host, batch_size=args.batch_size,
        )
        x_tr, q_ev = x_all[:len(train_rows)], x_all[len(train_rows):]
        y_all = _encode_ollama(
            [r["file_text"] for r in train_rows] + [f["file_text"] for f in eval_files],
            y_model, host=args.ollama_host, batch_size=args.batch_size,
        )
        y_tr, f_ev = y_all[:len(train_rows)], y_all[len(train_rows):]

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_train, X=x_tr, Y=y_tr)
    args.out_eval.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_eval,
        query_keys=np.array([q["key"] for q in eval_queries]),
        query_vecs=q_ev,
        file_keys=np.array([f["key"] for f in eval_files]),
        file_vecs=f_ev,
    )
    print(f"Saved train embeddings -> {args.out_train} (X={x_tr.shape}, Y={y_tr.shape}, {args.out_train.stat().st_size / 1024:.1f} KB)")
    print(f"Saved eval  embeddings -> {args.out_eval} (Q={q_ev.shape}, F={f_ev.shape}, {args.out_eval.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
