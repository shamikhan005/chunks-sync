"""Pinned CPU encoder for the retrieval benchmark. No remote inference."""

import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/retrieval"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_ID = f"{MODEL}@{REVISION}:fp32:mean:l2:256"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
ASSETS = {
    "model.onnx": (
        f"{BASE}/onnx/model.onnx",
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    ),
    "tokenizer.json": (
        f"{BASE}/tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    "dev-v1.1.json": (
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
        "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    ),
}


def prepare(download=False):
    for name, (url, expected) in ASSETS.items():
        path = DATA / name
        if not path.exists() and download:
            DATA.mkdir(exist_ok=True, parents=True)
            with urlopen(
                Request(url, headers={"User-Agent": "chunks-sync-benchmark/1.0"}),
                timeout=120,
            ) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected bytes for {name}")
            path.write_bytes(data)
        if not path.exists():
            raise FileNotFoundError(f"Missing {name}. Run with --download.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")


class MiniLM:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(6, os.cpu_count() or 1)
        self.session = ort.InferenceSession(
            str(DATA / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, texts):
        import numpy as np

        result = []
        for start in range(0, len(texts), 32):
            encoded = self.tokenizer.encode_batch(texts[start : start + 32])
            inputs = {
                key: np.asarray([getattr(row, attr) for row in encoded], dtype=np.int64)
                for key, attr in (
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                )
            }
            hidden = self.session.run(None, inputs)[0]
            mask = inputs["attention_mask"][:, :, None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            result.extend(pooled.tolist())
        return result
