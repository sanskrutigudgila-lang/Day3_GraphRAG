from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from config import HOPS, MAX_TRIPLES, TOP_CHUNKS, KEYWORD_K
from graph_store import store
from llm import llm, ask_json


class State(TypedDict, total=False):
    question: str
    top_k: int
    entities: list
    nodes: list
    triples: list
    chunk_ids: list
    answer: str


def extract_entities(s: State):
    ents = ask_json("List the named entities / key concepts in this question as a JSON array "
                    f"of strings. Return ONLY JSON.\nQuestion: {s['question']}")
    return {"entities": [e for e in ents if isinstance(e, str)]}


def graph_retrieve(s: State):
    seeds = store.find_nodes(s["entities"])
    nodes, triples = store.neighborhood(seeds, hops=HOPS)
    cids = list(dict.fromkeys(t[3] for t in triples))[:s.get('top_k') or TOP_CHUNKS]
    return {"nodes": list(nodes), "triples": triples[:MAX_TRIPLES], "chunk_ids": cids}


def keyword_fallback(s: State):
    return {"chunk_ids": store.keyword_chunks(s["question"], s.get("top_k") or KEYWORD_K), "nodes": [], "triples": []}


def route(s: State):
    return "generate" if s["triples"] else "keyword_fallback"


def generate(s: State):
    facts = "\n".join(f"- {a} --[{r}]--> {b}" for a, r, b, _ in s["triples"]) or "(none)"
    ctx = "\n\n".join(f"[{c}] {store.chunks[c]['text']}" for c in s["chunk_ids"] if c in store.chunks)
    prompt = ("Answer the question using ONLY the knowledge-graph facts and passages below. "
              "Cite passage ids like [abc123]. If the answer isn't there, say so.\n\n"
              f"Graph facts:\n{facts}\n\nPassages:\n{ctx}\n\nQuestion: {s['question']}")
    return {"answer": llm.invoke(prompt).content}


b = StateGraph(State)
b.add_node("extract_entities", extract_entities)
b.add_node("graph_retrieve", graph_retrieve)
b.add_node("keyword_fallback", keyword_fallback)
b.add_node("generate", generate)
b.add_edge(START, "extract_entities")
b.add_edge("extract_entities", "graph_retrieve")
b.add_conditional_edges("graph_retrieve", route, ["generate", "keyword_fallback"])
b.add_edge("keyword_fallback", "generate")
b.add_edge("generate", END)
rag = b.compile()
