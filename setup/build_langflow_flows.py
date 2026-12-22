"""Builds the Lab 6, 7 and 8 Langflow flows through the Langflow API (Langflow must be running on :7860).

Creates the flows in Langflow AND exports them to langflow_flows/*.json so they can be imported anywhere.
"""
import copy
import json
import random
import string
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:7860/api/v1"
OUT = ROOT / "langflow_flows"
COMP = OUT / "components"
OLLAMA = "http://127.0.0.1:11434"
LLM = "qwen2.5:3b"

S = requests.Session()
S.headers["Authorization"] = "Bearer " + S.get(f"{API}/auto_login", timeout=60).json()["access_token"]
ALL = {n: c for cat, comps in S.get(f"{API}/all", timeout=120).json().items() if cat != "component_display_names"
       for n, c in comps.items()}


def rid():
    return "".join(random.choices(string.ascii_letters + string.digits, k=5))


class Flow:
    def __init__(self, name, description):
        self.name, self.description, self.nodes, self.edges = name, description, [], []

    def add(self, comp, x, y, values=None, code_file=None):
        if code_file:
            r = S.post(f"{API}/custom_component", json={"code": (COMP / code_file).read_text(encoding="utf-8")}, timeout=120)
            r.raise_for_status()
            node = r.json()["data"]
            node["template"]["code"]["value"] = (COMP / code_file).read_text(encoding="utf-8")
            ctype = r.json()["type"]
        else:
            node = copy.deepcopy(ALL[comp])
            ctype = comp
        nid = f"{ctype.split(':')[-1].split('@')[0]}-{rid()}"
        for k, v in (values or {}).items():
            node["template"][k]["value"] = v
        self.nodes.append({"id": nid, "type": "genericNode", "position": {"x": x, "y": y},
                           "data": {"id": nid, "type": ctype, "node": node}})
        return nid

    def prompt(self, x, y, template):
        nid = self.add("Prompt Template", x, y)
        node = next(n for n in self.nodes if n["id"] == nid)["data"]["node"]
        node["template"]["template"]["value"] = template
        r = S.post(f"{API}/validate/prompt", json={"name": "template", "template": template, "frontend_node": node}, timeout=60)
        r.raise_for_status()
        next(n for n in self.nodes if n["id"] == nid)["data"]["node"] = r.json()["frontend_node"]
        return nid

    def _node(self, nid):
        return next(n for n in self.nodes if n["id"] == nid)

    def link(self, src, out_name, tgt, field):
        sn, tn = self._node(src), self._node(tgt)
        out = next(o for o in sn["data"]["node"]["outputs"] if o["name"] == out_name)
        f = tn["data"]["node"]["template"][field]
        sh = {"dataType": sn["data"]["type"], "id": src, "name": out_name, "output_types": out.get("types", [])}
        th = {"fieldName": field, "id": tgt, "inputTypes": f.get("input_types", []), "type": f.get("type", "str")}
        enc = lambda h: json.dumps(h, separators=(",", ":")).replace('"', "œ")
        self.edges.append({"id": f"reactflow__edge-{src}{enc(sh)}-{tgt}{enc(th)}", "source": src, "target": tgt,
                           "sourceHandle": enc(sh), "targetHandle": enc(th), "data": {"sourceHandle": sh, "targetHandle": th},
                           "animated": False, "className": ""})

    def save(self):
        body = {"name": self.name, "description": self.description,
                "data": {"nodes": self.nodes, "edges": self.edges, "viewport": {"x": 40, "y": 60, "zoom": 0.75}}}
        for f in S.get(f"{API}/flows/", params={"get_all": True}, timeout=60).json():
            if isinstance(f, dict) and f.get("name") == self.name:
                S.delete(f"{API}/flows/{f['id']}", timeout=60)
        r = S.post(f"{API}/flows/", json=body, timeout=60)
        r.raise_for_status()
        fid = r.json()["id"]
        fname = OUT / (self.name.split(":")[0].lower().replace(" ", "") + "_" +
                       self.name.split(":")[1].strip().lower().replace(" ", "_").replace("&", "and") + ".json")
        fname.write_text(json.dumps(body, indent=1), encoding="utf-8")
        print(f"created {self.name}  id={fid}  → {fname.name}")
        return fid


def ollama(f, x, y, temp=0.2, system=""):
    return f.add("ext:ollama:ChatOllamaComponent@official", x, y,
                 {"base_url": OLLAMA, "model_name": LLM, "temperature": temp, **({"system_message": system} if system else {})})


def run(fid, text, all_outputs=False):
    global KEY
    if "KEY" not in globals():
        KEY = S.post(f"{API}/api_key/", json={"name": "lab-test"}, timeout=60).json()["api_key"]
    r = requests.post(f"{API}/run/{fid}", json={"input_value": text, "input_type": "chat", "output_type": "chat"},
                      headers={"x-api-key": KEY}, timeout=600)
    if not r.ok:
        return f"ERROR {r.status_code}: {r.text[:500]}"
    try:
        outs = [o["results"]["message"]["text"] for o in r.json()["outputs"][0]["outputs"] if o.get("results")]
        return "\n---\n".join(outs) if all_outputs else outs[0]
    except Exception:
        return json.dumps(r.json())[:800]


# ---------------------------------------------------------------- Lab 6: tool-calling agent
f6 = Flow("Lab 6: Tool Calling Agent", "Chat Input → Tool Calling Agent (Ollama Qwen2.5 + offline tools) → Chat Output")
ci = f6.add("ChatInput", 0, 200)
llm6 = ollama(f6, 0, 420, 0.0)
tl = f6.add(None, 0, 700, code_file="lab6_offline_tools.py")
ag = f6.add("ToolCallingAgent", 480, 260, {"system_prompt": "You are a helpful lab assistant. ALWAYS use the calculator "
            "tool for arithmetic (write percentages as x*p/100), get_datetime for today's date/time, unit_converter for "
            "conversions and search_knowledge_base for AI concepts. After using tools, give a short final answer and name the tools used."})
co = f6.add("ChatOutput", 960, 300)
f6.link(ci, "message", ag, "input_value")
f6.link(llm6, "model_output", ag, "model")
f6.link(tl, "tools", ag, "tools")
f6.link(ag, "response", co, "input_value")
id6 = f6.save()

# ---------------------------------------------------------------- Lab 7: scrape & summarize
f7 = Flow("Lab 7: Scrape and Summarize", "Chat Input (URL or saved id) → Python Article Scraper → Prompt → Ollama → Chat Output")
ci = f7.add("ChatInput", 0, 250)
sc = f7.add(None, 380, 200, code_file="lab7_article_scraper.py")
pr = f7.prompt(760, 200, "You are a precise research assistant. Summarize the article below.\n\n"
               "Write: a one-line overview, then 5 bullet points with the key ideas, then 5 keywords.\n"
               "Use ONLY information from the article.\n\n{article}")
llm7 = ollama(f7, 1140, 200, 0.2)
co = f7.add("ChatOutput", 1520, 250)
f7.link(ci, "message", sc, "source")
f7.link(sc, "article", pr, "article")
f7.link(pr, "prompt", llm7, "input_value")
f7.link(llm7, "text_output", co, "input_value")
id7 = f7.save()

# ---------------------------------------------------------------- Lab 8: RAG agent
f8 = Flow("Lab 8: RAG Agent", "Chat Input → Ollama Embeddings + Local Chroma Retriever → Prompt (context + question) → Ollama → Chat Output")
ci = f8.add("ChatInput", 0, 300)
emb = f8.add("ext:ollama:OllamaEmbeddingsComponent@official", 0, 560, {"base_url": OLLAMA, "model_name": "nomic-embed-text"})
rt = f8.add(None, 400, 360, code_file="lab8_local_chroma_retriever.py")
pr = f8.prompt(800, 260, "You are a RAG assistant. Answer the question using ONLY the context. Cite sources as [1], [2]. "
               "If the context does not contain the answer, say \"I could not find this in the knowledge base.\"\n\n"
               "Context:\n{context}\n\nQuestion: {question}\nAnswer:")
llm8 = ollama(f8, 1180, 300, 0.1)
co = f8.add("ChatOutput", 1560, 340)
f8.link(ci, "message", rt, "search_query")
f8.link(emb, "embeddings", rt, "embedding")
f8.link(rt, "context", pr, "context")
f8.link(ci, "message", pr, "question")
f8.link(pr, "prompt", llm8, "input_value")
f8.link(llm8, "text_output", co, "input_value")
id8 = f8.save()

# ---------------------------------------------------------------- Lab 9: document search + RAG
f9 = Flow("Lab 9: Document Search and RAG", "Chat Input → Document Search (ChromaDB + BM25 hybrid) → [search results] + Prompt → Ollama → RAG answer")
ci = f9.add("ChatInput", 0, 300)
emb = f9.add("ext:ollama:OllamaEmbeddingsComponent@official", 0, 580, {"base_url": OLLAMA, "model_name": "nomic-embed-text"})
dsn = f9.add(None, 420, 340, code_file="lab9_document_search.py")
res_out = f9.add("ChatOutput", 860, 40)
pr = f9.prompt(860, 360, "You are a document search assistant. Using ONLY the search results below, answer the question in "
               "2-4 sentences and cite the results you used as [1], [2]. If the results do not contain the answer, say "
               "\"No matching document found.\"\n\nSearch results:\n{results}\n\nQuestion: {question}\nAnswer:")
llm9 = ollama(f9, 1260, 360, 0.1)
co = f9.add("ChatOutput", 1660, 400)
f9.link(ci, "message", dsn, "query")
f9.link(emb, "embeddings", dsn, "embedding")
f9.link(dsn, "sources", res_out, "input_value")
f9.link(dsn, "results", pr, "results")
f9.link(ci, "message", pr, "question")
f9.link(pr, "prompt", llm9, "input_value")
f9.link(llm9, "text_output", co, "input_value")
id9 = f9.save()

# ---------------------------------------------------------------- Lab 9b: upload a file, then RAG on it
f9b = Flow("Lab 9b: Upload a File and Ask (RAG)", "File (upload TXT/PDF/DOCX/MD) → Document Search over that file → Prompt → Ollama → answer")
sample = ROOT / "data" / "samples" / "generative_ai_concepts.txt"
up = S.post(API.replace("/v1", "/v2") + "/files", files={"file": (sample.name, sample.open("rb"), "text/plain")}, timeout=60).json()
fl = f9b.add("File", 0, 40, {"path": [up["path"]]})
next(n for n in f9b.nodes if n["id"] == fl)["data"]["node"]["template"]["path"]["file_path"] = [up["path"]]
ci = f9b.add("ChatInput", 0, 380)
emb = f9b.add("ext:ollama:OllamaEmbeddingsComponent@official", 0, 640, {"base_url": OLLAMA, "model_name": "nomic-embed-text"})
dsn = f9b.add(None, 440, 300, {"mode": "hybrid", "top_k": 6}, code_file="lab9_document_search.py")
res_out = f9b.add("ChatOutput", 880, 20)
pr = f9b.prompt(880, 340, "Answer the question using ONLY the uploaded document excerpts below, and cite them as [1], [2]. "
                "If the answer is not in them, say \"The uploaded file does not contain this.\"\n\n"
                "Document excerpts:\n{results}\n\nQuestion: {question}\nAnswer:")
llm9b = ollama(f9b, 1280, 340, 0.1)
co = f9b.add("ChatOutput", 1680, 380)
f9b.link(fl, "message", dsn, "uploaded")
f9b.link(ci, "message", dsn, "query")
f9b.link(emb, "embeddings", dsn, "embedding")
f9b.link(dsn, "sources", res_out, "input_value")
f9b.link(dsn, "results", pr, "results")
f9b.link(ci, "message", pr, "question")
f9b.link(pr, "prompt", llm9b, "input_value")
f9b.link(llm9b, "text_output", co, "input_value")
id9b = f9b.save()

if "--test" in sys.argv:
    print("\nLab 9b →", run(id9b, "What is the monthly mess fee and when does the gate close on Saturday?", all_outputs=True))
    print("\nLab 9 →", run(id9, "how can a model generate new images from random noise"))
    print("\nLab 6 →", run(id6, "What is 15% of 2480 plus sqrt(144)? And convert 10 km to miles."))
    print("\nLab 7 →", run(id7, "variational_autoencoder")[:900])
    print("\nLab 8 →", run(id8, "How many marks is LCA2 and which assignments does it cover?"))
