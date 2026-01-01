import asyncio
import json
import re
import secrets

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pgvector import Vector
from pydantic import BaseModel, Field

from app.agent import agent_graph
from app.config import APP_API_KEY, APP_ID, EXPECTED_MIGRATION
from app.db import connect
from app.embedding import embed

app = FastAPI(title=APP_ID)

NONCE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class DocumentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


def require_api_key(authorization: str | None = Header(default=None)):
    if not APP_API_KEY:
        raise HTTPException(status_code=503, detail="APP_API_KEY is not configured")
    supplied = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
    if not secrets.compare_digest(supplied.encode("utf-8"), APP_API_KEY.encode("utf-8")):
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")


@app.post("/documents", status_code=201, dependencies=[Depends(require_api_key)])
def create_document(payload: DocumentRequest):
    with connect(vector=True) as conn:
        row = conn.execute(
            "INSERT INTO documents (content, embedding) VALUES (%s, %s) RETURNING id",
            (payload.text, Vector(embed(payload.text))),
        ).fetchone()
    return {"id": row[0]}


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/chat", dependencies=[Depends(require_api_key)])
async def chat(payload: ChatRequest, pace_ms: int = Query(default=50, ge=0, le=2000)):
    async def stream():
        state = {"question": payload.message}
        async for mode, item in agent_graph.astream(state, stream_mode=["updates", "messages"]):
            if mode == "updates" and "retrieve" in item:
                yield sse("sources", [doc["id"] for doc in item["retrieve"]["documents"]])
            elif mode == "messages":
                chunk, metadata = item
                if metadata.get("langgraph_node") == "generate" and chunk.content:
                    yield sse("token", {"text": chunk.content})
                    await asyncio.sleep(pace_ms / 1000)
        yield sse("done", {})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def check_database(nonce):
    with connect() as conn:
        conn.execute("SELECT 1")
        if nonce:
            conn.execute(
                "INSERT INTO health_probe (nonce) VALUES (%s) "
                "ON CONFLICT (nonce) DO UPDATE SET created_at = now()",
                (nonce,),
            )
            row = conn.execute("SELECT nonce FROM health_probe WHERE nonce = %s", (nonce,)).fetchone()
            if row is None:
                raise RuntimeError("nonce round trip failed")
    return "database reachable"


def check_migrations():
    with connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM schema_migrations WHERE version = %s", (EXPECTED_MIGRATION,)
        ).fetchone()
    if row is None:
        raise RuntimeError(f"migration {EXPECTED_MIGRATION} not applied")
    return f"{EXPECTED_MIGRATION} applied"


def check_pgvector():
    with connect() as conn:
        row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    if row is None:
        raise RuntimeError("extension vector not installed")
    return f"vector {row[0]} installed"


def check_agent():
    result = agent_graph.invoke({"question": "health probe"})
    if not result.get("answer"):
        raise RuntimeError("agent returned an empty answer")
    return "agent answered with the stub model"


def check_secrets():
    if not APP_API_KEY:
        raise RuntimeError("APP_API_KEY is not set")
    return "required secrets present"


@app.get("/health")
def health(nonce: str | None = None):
    if nonce is not None and not NONCE_PATTERN.match(nonce):
        return JSONResponse({"error": "invalid nonce"}, status_code=400)
    checks = {}
    steps = [
        ("database", lambda: check_database(nonce)),
        ("migrations", check_migrations),
        ("pgvector", check_pgvector),
        ("agent", check_agent),
        ("secrets", check_secrets),
    ]
    for name, step in steps:
        try:
            checks[name] = {"ok": True, "detail": step()}
        except Exception as error:
            checks[name] = {"ok": False, "detail": f"{type(error).__name__}: {str(error)[:120]}"}
    healthy = all(item["ok"] for item in checks.values())
    body = {"app": APP_ID, "status": "ok" if healthy else "fail", "checks": checks, "nonce": nonce}
    return JSONResponse(body, status_code=200 if healthy else 503)
