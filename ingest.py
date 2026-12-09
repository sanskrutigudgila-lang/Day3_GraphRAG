import io, uuid
from concurrent.futures import ThreadPoolExecutor
from config import CHUNK_SIZE, INGEST_WORKERS
from graph_store import store
from llm import ask_json

PROMPT = """Extract a knowledge graph from the text. Return ONLY a JSON array of
[subject, relation, object] triples. Use short, canonical entity names (full names,
no pronouns) and short relation phrases (e.g. "founded", "located in").

Text:
{text}"""


def read_file(name: str, data: bytes) -> str:
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


def chunk(text, size=CHUNK_SIZE):
    paras, cur, out = text.split("\n\n"), "", []
    for p in paras:
        if len(cur) + len(p) > size and cur:
            out.append(cur.strip()); cur = ""
        cur += p + "\n\n"
    if cur.strip():
        out.append(cur.strip())
    return out


def ingest_file(name: str, data: bytes):
    chunks = [(uuid.uuid4().hex[:8], c) for c in chunk(read_file(name, data))]

    def work(item):
        cid, text = item
        for attempt in range(3):  # LLM output is occasionally malformed/truncated JSON
            try:
                return cid, text, ask_json(PROMPT.format(text=text))
            except Exception as e:
                print(f"extraction retry {attempt + 1} for chunk {cid}: {e!r}", flush=True)
        return cid, text, []

    with ThreadPoolExecutor(INGEST_WORKERS) as ex:
        results = list(ex.map(work, chunks))
    n = 0
    for cid, text, triples in results:
        store.add_chunk(cid, text, name)
        for t in triples:
            if isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) and x.strip() for x in t):
                store.add_triple(t[0], t[1], t[2], cid); n += 1
    store.save()
    return {"chunks": len(chunks), "triples": n}
