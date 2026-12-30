from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.ingest import run_ingestion
from src.rag_engine import ClinicalRAG

rag_system: ClinicalRAG | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_system
    run_ingestion()
    rag_system = ClinicalRAG()
    yield
    if rag_system is not None:
        rag_system.close()


app = FastAPI(title="Clinical Protocol RAG API", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str = Field(
        ..., min_length=3, max_length=500, description="Clinical question to ask"
    )


class SourceItem(BaseModel):
    text: str
    source: str
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]


@app.get("/health")
def health_check() -> dict:
    return {"status": "healthy", "service": "clinical-rag-api"}


@app.post("/ask", response_model=QueryResponse)
def ask_protocol(request: QueryRequest) -> dict:
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system is not initialized")
    return rag_system.ask(request.question)
