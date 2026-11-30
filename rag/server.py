"""HTTP API.  uvicorn rag.server:app --port 8000"""
import logging

from dotenv import load_dotenv

load_dotenv()  # before importing core, which reads env into Settings

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from rag import core  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
app = FastAPI(title="Cost-efficient RAG (LanceDB)")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=core.Settings().top_k, ge=1, le=50)
    doc_type: str | None = Field(default=None, pattern="^(pdf|html|md)$")
    source: str | None = None


class Ingest(BaseModel):
    path: str = "corpus"


@app.get("/health")
def health():
    try:
        return {"status": "ok", "vectors": core.open_table(core.Settings()).count_rows()}
    except RuntimeError as e:
        return {"status": "empty", "detail": str(e)}


@app.post("/ingest")
def ingest(req: Ingest):
    try:
        return core.ingest_path(req.path)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.post("/query")
def query(req: Query):
    try:
        return core.answer(req.question, k=req.k, doc_type=req.doc_type, source=req.source)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
