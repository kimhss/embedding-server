from fastapi import APIRouter, HTTPException, Request

from app.core.config import settings
from app.models.schema import EmbeddingRequest, EmbeddingResponse, HealthResponse
from app.services.embedding_service import EmbeddingService

router = APIRouter()


def _svc(request: Request) -> EmbeddingService:
    return request.app.state.embedding_service


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    svc = _svc(request)
    return HealthResponse(
        status="ok",
        model=svc.model_name,
        dimension=svc.dimension,
        device=svc.device,
    )


@router.post("/embed", response_model=EmbeddingResponse)
async def embed(req: EmbeddingRequest, request: Request) -> EmbeddingResponse:
    if len(req.texts) > settings.max_batch_size:
        raise HTTPException(
            status_code=422,
            detail=f"Batch size {len(req.texts)} exceeds max_batch_size={settings.max_batch_size}",
        )

    svc = _svc(request)
    try:
        result = await svc.embed(req.texts, return_sparse=req.return_sparse)
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}") from e

    return EmbeddingResponse(
        model=svc.model_name,
        dimension=svc.dimension,
        embeddings=result["dense"],
        sparse_embeddings=result["sparse"],
    )
