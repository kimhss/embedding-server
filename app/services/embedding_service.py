import asyncio
import os
from functools import partial
from typing import List

import torch
from FlagEmbedding import BGEM3FlagModel

from app.core.config import settings


def _resolve_device() -> str:
    """
    Priority: MPS (Apple Silicon) > CUDA > CPU.

    NOTE: Docker Desktop on macOS does NOT expose Metal to containers.
    MPS will only be available when running the server natively on the host.
    Set PYTORCH_ENABLE_MPS_FALLBACK=1 in the environment to let unsupported
    MPS ops fall back to CPU instead of raising an error.
    """
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _use_fp16(device: str) -> bool:
    # fp16 is well-supported on CUDA; MPS has partial fp16 ops, so stay safe.
    return device == "cuda"


class EmbeddingService:
    def __init__(self) -> None:
        self.model_name = settings.model_name
        self.device = _resolve_device()

        # asyncio.Semaphore must be created inside the running event loop.
        # We defer creation to the first call via _get_semaphore().
        self._semaphore: asyncio.Semaphore | None = None

        self._model = BGEM3FlagModel(
            self.model_name,
            use_fp16=_use_fp16(self.device),
            device=self.device,
            cache_dir=settings.model_cache_dir or os.path.expanduser("~/.cache/huggingface"),
        )

        # Warm-up: forces MPS kernel compilation so the first real request
        # isn't penalised by JIT overhead.
        self._model.encode(["warmup"], batch_size=1, max_length=16)

        probe = self._model.encode(["dim"], batch_size=1, max_length=8)
        self._dimension: int = len(probe["dense_vecs"][0])

    @property
    def dimension(self) -> int:
        return self._dimension

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(settings.max_concurrent)
        return self._semaphore

    async def embed(
        self,
        texts: List[str],
        *,
        return_sparse: bool = False,
    ) -> dict:
        cleaned = [self._clean(t) for t in texts]

        encode_fn = partial(
            self._model.encode,
            cleaned,
            batch_size=min(len(cleaned), settings.max_batch_size),
            max_length=settings.max_text_length,
            return_dense=True,
            return_sparse=return_sparse,
            return_colbert_vecs=False,
        )

        loop = asyncio.get_running_loop()
        async with self._get_semaphore():
            result = await loop.run_in_executor(None, encode_fn)

        dense: List[List[float]] = result["dense_vecs"].tolist()

        sparse = None
        if return_sparse:
            sparse = [
                {str(token_id): float(weight) for token_id, weight in weights.items()}
                for weights in result["lexical_weights"]
            ]

        return {"dense": dense, "sparse": sparse}

    @staticmethod
    def _clean(text: str) -> str:
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")
        text = text.strip()
        if not text:
            raise ValueError("text must not be empty")
        # Truncate by characters as a token-count proxy.
        return text[: settings.max_text_length]
