"""
data.py — Zero-copy byte-level (vocab=256) memmap dataset pipeline for exact bits-per-byte LM evaluation.

Caches flat uint8 `train.bin` and `val.bin` once per session/Drive directory so repeated
multi-arm sweeps on Colab A100/G4 reuse the same binary files without Python list overhead
or redundant tokenization.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import torch
from torch import Tensor


def _generate_synthetic_corpus(num_bytes: int, seed: int = 1234) -> bytes:
    """Generate deterministic structured pseudo-English text for offline/CPU unit tests."""
    rng = np.random.default_rng(seed)
    vocab = [
        b"the ", b"matrix ", b"singular ", b"value ", b"spectrum ", b"rotates ",
        b"orthogonal ", b"basis ", b"gradient ", b"converges ", b"smoothly ",
        b"under ", b"polar ", b"transport ", b"and ", b"preserves ", b"effective ",
        b"rank ", b"across ", b"every ", b"layer ", b"with ", b"bounded ", b"norm.\n",
        b"in ", b"contrast ", b"unnormalized ", b"readouts ", b"drift ", b"toward ",
        b"collapse ", b"unless ", b"decoupled ", b"by ", b"adamw ", b"weights.\n",
    ]
    # Biased Zipfian-like transition weights so a tiny LM genuinely learns non-trivial bpb
    n = len(vocab)
    chunks = []
    total = 0
    prev = 0
    while total < num_bytes:
        # Next word strongly correlated with previous word + small exploration
        if rng.random() < 0.72:
            nxt = (prev + int(rng.integers(1, 4))) % n
        else:
            nxt = int(rng.integers(0, n))
        tok = vocab[nxt]
        chunks.append(tok)
        total += len(tok)
        prev = nxt
    return b"".join(chunks)[:num_bytes]


def _write_uint8_bin(path: str, raw: bytes) -> int:
    arr = np.frombuffer(raw, dtype=np.uint8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        arr.tofile(f)
    os.replace(tmp, path)
    return int(arr.size)


def prepare_byte_dataset(
    dataset_name: str = "wikitext103",
    cache_dir: str = "./data_cache",
    max_train_bytes: Optional[int] = None,
    max_val_bytes: Optional[int] = None,
    force_rebuild: bool = False,
) -> "ByteMemmapDataset":
    """Build or load cached `train.bin` / `val.bin` uint8 byte memmaps.

    Supported `dataset_name`:
      - `'wikitext103'`: Hugging Face `Salesforce/wikitext` (`wikitext-103-raw-v1`)
      - `'wikitext2'`:   Hugging Face `Salesforce/wikitext` (`wikitext-2-raw-v1`)
      - `'synthetic'`:   Deterministic offline structured text (fast CPU verification)
      - Path to any local UTF-8 `.txt` file (95% train / 5% val split)
    """
    safe_tag = os.path.basename(dataset_name).replace(".", "_").replace("/", "_")
    if max_train_bytes is not None and max_train_bytes > 64_000_000:
        safe_tag = f"{safe_tag}_{max_train_bytes // 1_000_000}mb"
    ds_dir = os.path.join(cache_dir, f"bytes_{safe_tag}")
    os.makedirs(ds_dir, exist_ok=True)
    train_bin = os.path.join(ds_dir, "train.bin")
    val_bin = os.path.join(ds_dir, "val.bin")
    meta_path = os.path.join(ds_dir, "meta.json")

    if not force_rebuild and os.path.exists(train_bin) and os.path.exists(val_bin) and os.path.exists(meta_path):
        return ByteMemmapDataset(train_bin, val_bin, meta_path)

    if dataset_name == "synthetic":
        n_tr = max_train_bytes or 262_144
        n_va = max_val_bytes or 65_536
        tr_bytes = _generate_synthetic_corpus(n_tr, seed=1001)
        va_bytes = _generate_synthetic_corpus(n_va, seed=2002)
        source_desc = "synthetic_markov_ascii"
    elif os.path.isfile(dataset_name):
        with open(dataset_name, "rb") as f:
            raw = f.read()
        split = max(1, int(len(raw) * 0.95))
        tr_bytes = raw[:split]
        va_bytes = raw[split:]
        if max_train_bytes is not None:
            tr_bytes = tr_bytes[:max_train_bytes]
        if max_val_bytes is not None:
            va_bytes = va_bytes[:max_val_bytes]
        source_desc = f"local_file:{os.path.abspath(dataset_name)}"
    elif dataset_name in ("wikitext103", "wikitext2"):
        try:
            from datasets import load_dataset
        except ImportError:
            import subprocess
            import sys

            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
            from datasets import load_dataset

        cfg_name = "wikitext-103-raw-v1" if dataset_name == "wikitext103" else "wikitext-2-raw-v1"
        ds = load_dataset("Salesforce/wikitext", cfg_name)

        def _collect_bytes(split_ds, limit: Optional[int]) -> bytes:
            buf = bytearray()
            for row in split_ds:
                txt = row.get("text", "")
                if not txt:
                    continue
                b = (txt + "\n").encode("utf-8", errors="ignore")
                buf.extend(b)
                if limit is not None and len(buf) >= limit:
                    del buf[limit:]
                    break
            return bytes(buf)

        tr_bytes = _collect_bytes(ds["train"], max_train_bytes)
        va_bytes = _collect_bytes(ds["validation"], max_val_bytes)
        source_desc = f"Salesforce/wikitext:{cfg_name}"
    else:
        raise ValueError(
            f"Unsupported dataset_name={dataset_name!r}. Expected 'wikitext103', 'wikitext2', 'synthetic', or a local file."
        )

    n_train = _write_uint8_bin(train_bin, tr_bytes)
    n_val = _write_uint8_bin(val_bin, va_bytes)
    meta = {
        "dataset_name": dataset_name,
        "source": source_desc,
        "vocab_size": 256,
        "train_bytes": n_train,
        "val_bytes": n_val,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return ByteMemmapDataset(train_bin, val_bin, meta_path)


class ByteMemmapDataset:
    """Read-only zero-copy uint8 memmap sampler for train & deterministic validation windows."""

    def __init__(self, train_bin: str, val_bin: str, meta_path: Optional[str] = None):
        self.train_bin = train_bin
        self.val_bin = val_bin
        self.train_data = np.memmap(train_bin, dtype=np.uint8, mode="r")
        self.val_data = np.memmap(val_bin, dtype=np.uint8, mode="r")
        if meta_path and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.meta: Dict[str, object] = json.load(f)
        else:
            self.meta = {
                "vocab_size": 256,
                "train_bytes": int(self.train_data.size),
                "val_bytes": int(self.val_data.size),
            }

    @property
    def train_size(self) -> int:
        return int(self.train_data.size)

    @property
    def val_size(self) -> int:
        return int(self.val_data.size)

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        split: str = "train",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Tensor, Tensor]:
        arr = self.train_data if split == "train" else self.val_data
        max_start = len(arr) - seq_len - 1
        assert max_start > 0, f"{split} split ({len(arr)} bytes) too short for seq_len={seq_len}"
        if rng is None:
            starts = np.random.randint(0, max_start, size=(batch_size,))
        else:
            starts = rng.integers(0, max_start, size=(batch_size,))

        offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
        idx = starts[:, None] + offsets
        chunk = np.asarray(arr[idx], dtype=np.int64)
        x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=device.type == "cuda")
        y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=device.type == "cuda")
        return x, y

    def iter_eval_batches(
        self,
        batch_size: int,
        seq_len: int,
        num_batches: int,
        device: torch.device,
    ) -> Iterator[Tuple[Tensor, Tensor]]:
        """Deterministic strided windows over val.bin so every optimizer arm evaluates identical bytes."""
        arr = self.val_data
        max_start = len(arr) - seq_len - 1
        assert max_start > 0, f"val split ({len(arr)} bytes) too short for seq_len={seq_len}"
        total_seqs = batch_size * num_batches
        starts = np.linspace(0, max_start - 1, num=total_seqs, dtype=np.int64)
        offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
        for b in range(num_batches):
            sub_starts = starts[b * batch_size : (b + 1) * batch_size]
            chunk = np.asarray(arr[sub_starts[:, None] + offsets], dtype=np.int64)
            x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=device.type == "cuda")
            y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=device.type == "cuda")
            yield x, y
