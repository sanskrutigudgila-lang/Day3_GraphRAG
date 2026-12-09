# Graph RAG (LangGraph + OpenRouter + Sonnet 5.5)

Sample documents in `sample_data/` → an LLM extracts a knowledge graph → the graph is drawn as nodes and edges on a rotatable 3D sphere → ask questions answered by a LangGraph pipeline (entity extraction → graph retrieval with 2-hop expansion → cited answer; keyword fallback if the graph has no hits). Nodes used for an answer are highlighted in gold.

## Prerequisites
- Podman (or Python 3.12+ for running without containers)
- An OpenRouter API key (https://openrouter.ai/keys)

## Configure
Create `.env` (git-ignored) with your key — never commit it:
```
OPENROUTER_API_KEY=sk-or-v1-...
```
Optional: `MODEL=anthropic/claude-sonnet-5.5` (default).

## Deploy in a Podman pod
```bash
podman build -t graph-rag -f Containerfile .
podman pod create --name graph-rag-pod -p 8000:8000
podman run -d --pod graph-rag-pod --name graph-rag-app \
  --env-file .env -v graph-rag-data:/data graph-rag
```
Open http://localhost:8000

Logs: `podman logs -f graph-rag-app` · Status: `podman pod ps`
Stop/cleanup: `podman pod rm -f graph-rag-pod` (add `podman volume rm graph-rag-data` to wipe the graph).

## Run without containers
```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
set -a; . ./.env; set +a
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Use
1. Tick one or more files from the sample list (from `sample_data/`) and click **Build graph**. The graph is rebuilt from the selected files (takes a few seconds). To offer other documents, add them to `sample_data/` and rebuild the image.
2. Drag to rotate the sphere, scroll to zoom, hover a node for its name.
3. Ask e.g. *"Which companies connect Elon Musk to renewable energy?"* or *"Who invests in Anthropic and what else do they use?"* — related nodes/edges light up.

API: `GET /samples`, `POST /build {"files": [...]}`, `GET /graph`, `POST /ask {"question": ...}`, docs at `/docs`.

## Security
Rotate any API key that was shared in chat or logs.
