import json, math, os, re
import networkx as nx
from config import DATA_DIR, KEYWORD_K

PATH = os.path.join(DATA_DIR, "graph.json")


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


class GraphStore:
    def __init__(self):
        self.g = nx.MultiDiGraph()
        self.chunks: dict[str, dict] = {}  # id -> {text, source}
        self.load()

    def add_chunk(self, cid, text, source):
        self.chunks[cid] = {"text": text, "source": source}

    def add_triple(self, s, r, o, cid):
        for n in (s, o):
            k = norm(n)
            if k not in self.g:
                self.g.add_node(k, label=n.strip(), chunks=[])
            if cid not in self.g.nodes[k]["chunks"]:
                self.g.nodes[k]["chunks"].append(cid)
        self.g.add_edge(norm(s), norm(o), rel=r.strip(), chunk=cid)

    def find_nodes(self, entities):
        found = set()
        for e in entities:
            k = norm(e)
            if k in self.g:
                found.add(k)
                continue
            for n in self.g.nodes:
                if k and (k in n or n in k) and len(min(k, n, key=len)) > 2:
                    found.add(n)
        return found

    def neighborhood(self, seeds, hops=2):
        nodes = set(seeds)
        frontier = set(seeds)
        for _ in range(hops):
            nxt = set()
            for n in frontier:
                nxt |= set(self.g.successors(n)) | set(self.g.predecessors(n))
            frontier = nxt - nodes
            nodes |= nxt
        triples = [(u, d["rel"], v, d["chunk"]) for u, v, d in self.g.edges(data=True)
                   if u in nodes and v in nodes]
        return nodes, triples

    def keyword_chunks(self, question, k=KEYWORD_K):
        words = {w for w in re.findall(r"\w+", question.lower()) if len(w) > 3}
        scored = sorted(self.chunks.items(),
                        key=lambda kv: -len(words & set(re.findall(r"\w+", kv[1]["text"].lower()))))
        return [c for c, _ in scored[:k]]

    def to_json(self):
        nodes = list(self.g.nodes(data=True))
        n = max(len(nodes), 1)
        out = []
        golden = math.pi * (3 - math.sqrt(5))
        R = 100
        for i, (k, d) in enumerate(nodes):  # Fibonacci sphere
            y = 1 - 2 * (i + 0.5) / n
            r = math.sqrt(1 - y * y)
            t = golden * i
            out.append({"id": k, "label": d["label"], "degree": self.g.degree(k),
                        "x": R * r * math.cos(t), "y": R * y, "z": R * r * math.sin(t)})
        links = [{"source": u, "target": v, "rel": d["rel"]} for u, v, d in self.g.edges(data=True)]
        return {"nodes": out, "links": links}

    def reset(self):
        self.g.clear(); self.chunks.clear(); self.save()

    def save(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        data = {"graph": nx.node_link_data(self.g, edges="edges"), "chunks": self.chunks}
        with open(PATH, "w") as f:
            json.dump(data, f)

    def load(self):
        if os.path.exists(PATH):
            with open(PATH) as f:
                data = json.load(f)
            self.g = nx.node_link_graph(data["graph"], directed=True, multigraph=True, edges="edges")
            self.chunks = data["chunks"]


store = GraphStore()
