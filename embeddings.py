"""One shared CPU encoder. The initial install may download public model weights."""

import os
from functools import lru_cache

import numpy as np

from config import MODEL

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


@lru_cache(maxsize=1)
def encoder():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    options = dict(device="cpu", trust_remote_code=False, token=False)
    try:
        return SentenceTransformer(MODEL, local_files_only=True, **options)
    except OSError:
        return SentenceTransformer(MODEL, **options)


def embed(texts):
    vectors = encoder().encode(
        list(texts),
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype=np.float32)
