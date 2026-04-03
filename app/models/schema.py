from typing import List, Optional
from pydantic import BaseModel, Field


class EmbeddingRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)
    return_sparse: bool = False


class EmbeddingResponse(BaseModel):
    model: str
    dimension: int
    embeddings: List[List[float]]
    sparse_embeddings: Optional[List[dict]] = None


class HealthResponse(BaseModel):
    status: str
    model: str
    dimension: int
    device: str