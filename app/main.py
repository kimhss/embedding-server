import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.services.embedding_service import EmbeddingService


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model loading + warm-up is blocking (~10–30 s for BGE-M3).
    # Run it in the executor so we don't stall the event loop, but FastAPI
    # still won't accept traffic until lifespan completes.
    loop = asyncio.get_event_loop()
    app.state.embedding_service = await loop.run_in_executor(
        None, EmbeddingService
    )
    yield
    # No explicit teardown needed; PyTorch releases GPU memory on GC.


app = FastAPI(title="Embedding Server", version="2.0.0", lifespan=lifespan)
app.include_router(router)
