from __future__ import annotations
import os, re, asyncio, inspect, hmac
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from .pipeline import KnowledgeAssistant, PipelineConfig

ROOT = Path(__file__).resolve().parents[1]
FALLBACK = "I don't have enough information in the available documents to answer that."
CITATION_RE = re.compile(r"\[([^\],]+),\s*p\.(\d+)\]")

def validate_citations(answer: str, sources: list[dict]):
    known={(s["file"],int(s["page"])) for s in sources}
    found=[(m.group(1).strip(),int(m.group(2))) for m in CITATION_RE.finditer(answer)]
    invalid=[item for item in found if item not in known]
    return {"valid":bool(found) and not invalid,"found":found,"invalid":invalid}

class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)

class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
    confidence: float

class ExtractiveLLM:
    async def generate(self, question: str, contexts: list[dict]) -> str:
        if not contexts: return FALLBACK
        first=contexts[0]
        return first["snippet"]

class MockSafeAnswer:
    async def generate(self, question, contexts):
        if not contexts: return FALLBACK
        return contexts[0]["snippet"]


def create_app(engine=None, llm=None, api_key: Optional[str]=None, timeout_seconds: float=8.0):
    assistant=engine
    generator=llm or ExtractiveLLM()

    def get_assistant():
        nonlocal assistant
        if assistant is None:
            assistant = KnowledgeAssistant(ROOT)
        return assistant
    expected_key=api_key or os.getenv("RAG_API_KEY", "local-demo-key-change-me")
    app=FastAPI(title="Enterprise Knowledge Assistant API", version="1.0.0")

    async def require_key(x_api_key: str | None = Header(default=None)):
        if not x_api_key or not hmac.compare_digest(x_api_key, expected_key):
            raise HTTPException(status_code=401, detail="Missing or invalid API key. Provide X-API-Key.")
        return True

    @app.get("/health")
    async def health():
        return {"status":"ok","service":"enterprise-knowledge-assistant"}

    @app.get("/", response_class=HTMLResponse)
    async def demo_page():
        return """<!doctype html><html><head><title>Knowledge Assistant</title></head><body>
        <h2>Enterprise Knowledge Assistant</h2><p>Demo API: use Swagger at <a href='/docs'>/docs</a>.</p>
        <label>API key <input id='key' type='password' value='local-demo-key-change-me'></label><br>
        <textarea id='q' rows='3' cols='70' placeholder='Ask a policy question'></textarea><br>
        <button onclick='ask()'>Ask</button><pre id='out'></pre>
        <script>async function ask(){let r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json','X-API-Key':document.getElementById('key').value},body:JSON.stringify({question:document.getElementById('q').value})});document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2)}</script>
        </body></html>"""

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_key)])
    async def ask(request: AskRequest):
        try:
            config=PipelineConfig(use_bm25=True,use_reranker=True,top_k=request.top_k,candidate_k=50)
            hits=get_assistant().search(request.question,config=config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Retrieval failed: {type(exc).__name__}")
        if not hits:
            return AskResponse(answer=FALLBACK,sources=[],confidence=0.0)
        sources=[{"file":h["metadata"]["source"],"page":int(h["metadata"].get("page") or 1),"snippet":h["text"]} for h in hits]
        try:
            generated=generator.generate(request.question,sources)
            if inspect.isawaitable(generated): generated=await asyncio.wait_for(generated,timeout=timeout_seconds)
            answer=str(generated).strip()
        except asyncio.TimeoutError:
            answer=sources[0]["snippet"]
        except Exception:
            answer=sources[0]["snippet"]
        citation_check=validate_citations(answer,sources)
        if citation_check["invalid"]:
            answer=sources[0]["snippet"]
        if not CITATION_RE.search(answer):
            answer += f" [{sources[0]['file']}, p.{sources[0]['page']}]"
        if not validate_citations(answer,sources)["valid"]:
            answer=FALLBACK
            sources=[]
            confidence=0.0
        else:
            confidence=max(0.0,min(0.99,float(hits[0]["score"])/(float(hits[0]["score"])+0.5)))
        return AskResponse(answer=answer,sources=sources,confidence=round(confidence,3))
    return app

app=create_app()
