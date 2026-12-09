import os, time
from collections import Counter
import networkx as nx
import config
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from graph_store import store
from ingest import ingest_file
from rag_graph import rag

BASE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE, "sample_data")

LAST_BUILD = {}


def build_from(names):
    t0 = time.time()
    store.reset()
    res = {}
    for n in names:
        with open(os.path.join(SAMPLE_DIR, n), "rb") as f:
            res[n] = ingest_file(n, f.read())
    LAST_BUILD.update(seconds=round(time.time() - t0, 1), files=list(names))
    return res


@asynccontextmanager
async def lifespan(_):
    if not store.g.number_of_nodes():  # first start: show ALL sample data
        build_from(sample_names())
    yield


app = FastAPI(title="Graph RAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


class Q(BaseModel):
    question: str
    top_k: int = config.TOP_CHUNKS


class Build(BaseModel):
    files: list[str]


def sample_names():
    return sorted(n for n in os.listdir(SAMPLE_DIR) if os.path.isfile(os.path.join(SAMPLE_DIR, n)))


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"), headers={"Cache-Control": "no-store"})


@app.get("/samples")
def samples():
    return {"files": sample_names()}


@app.post("/build")
def build(b: Build):
    available = set(sample_names())
    chosen = [n for n in b.files if n in available]  # only known sample files
    if not chosen:
        raise HTTPException(400, "Select at least one sample file")
    res = build_from(chosen)
    return {"results": res, "build_seconds": LAST_BUILD.get("seconds"), "graph": store.to_json()}


@app.get("/stats")
def stats():
    g = store.g
    n, m = g.number_of_nodes(), g.number_of_edges()
    deg = sorted(((store.g.nodes[k]["label"], d) for k, d in g.degree()), key=lambda x: -x[1])
    per_file = Counter(store.chunks.get(d["chunk"], {}).get("source", "?") for _, _, d in g.edges(data=True))
    return {
        "hyperparameters": {
            "model": config.MODEL, "provider": "OpenRouter", "temperature": config.TEMPERATURE,
            "max_tokens": config.MAX_TOKENS, "chunk_size_chars": config.CHUNK_SIZE,
            "ingest_workers": config.INGEST_WORKERS, "graph_hops": config.HOPS,
            "max_triples_to_llm": config.MAX_TRIPLES, "top_k_chunks (default)": config.TOP_CHUNKS,
            "keyword_fallback_k": config.KEYWORD_K, "layout": "Fibonacci sphere, radius 100",
        },
        "kpis": {
            "nodes": n, "edges": m, "chunks": len(store.chunks),
            "avg_degree": round(2 * m / n, 2) if n else 0,
            "density": round(nx.density(g), 4) if n > 1 else 0,
            "connected_components": nx.number_weakly_connected_components(g) if n else 0,
            "unique_relations": len({d["rel"].lower() for _, _, d in g.edges(data=True)}),
            "last_build_seconds": LAST_BUILD.get("seconds"),
            "sources": LAST_BUILD.get("files", sorted(set(per_file))),
        },
        "triples_per_source": dict(per_file),
        "top_entities": [{"name": a, "degree": b} for a, b in deg[:10]],
        "top_relations": [{"name": a, "count": b} for a, b in
                          Counter(d["rel"].lower() for _, _, d in g.edges(data=True)).most_common(8)],
    }


@app.get("/graph")
def graph():
    return store.to_json()


@app.post("/ask")
def ask(q: Q):
    t0 = time.time()
    out = rag.invoke({"question": q.question, "top_k": max(1, min(q.top_k, 20))})
    kpi = {"latency_seconds": round(time.time() - t0, 1), "entities_found": len(out["entities"]),
           "nodes_retrieved": len(out["nodes"]), "triples_used": len(out["triples"]),
           "passages_used": len(out["chunk_ids"]), "retrieval": "graph" if out["triples"] else "keyword fallback"}
    chunks = [{"id": c, "source": store.chunks[c]["source"], "text": store.chunks[c]["text"]}
              for c in out["chunk_ids"] if c in store.chunks]
    return {"kpi": kpi, "top_k": max(1, min(q.top_k, 20)), "chunks": chunks, "answer": out["answer"], "entities": out["entities"], "nodes": out["nodes"],
            "triples": [{"s": a, "r": r, "o": b} for a, r, b, _ in out["triples"]]}
