"""Offline tools the Lab 6 agent can call. Each tool = a Python function + a JSON schema for the LLM."""
import ast
import json
import math
import operator
import re
from datetime import datetime, timedelta, timezone

from bs4 import BeautifulSoup

from .env import DATA, OUTPUTS

# ---------------------------------------------------------------- calculator (safe: no eval of arbitrary code)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.USub: operator.neg,
        ast.UAdd: operator.pos}
_FUNCS = {k: getattr(math, k) for k in ("sqrt", "sin", "cos", "tan", "log", "log10", "exp", "factorial", "ceil", "floor")}
_FUNCS.update(abs=abs, round=round, pi=math.pi, e=math.e)


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _FUNCS:
        return _FUNCS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


def calculator(expression: str):
    expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/")
    return {"expression": expression, "result": _eval(ast.parse(expr, mode="eval").body)}


# ---------------------------------------------------------------- date & time
def get_datetime(utc_offset_hours: float = 5.5):
    now = datetime.now(timezone(timedelta(hours=utc_offset_hours)))
    return {"date": now.strftime("%A, %d %B %Y"), "time": now.strftime("%I:%M %p"), "utc_offset": utc_offset_hours,
            "iso": now.isoformat(timespec="seconds")}


# ---------------------------------------------------------------- unit conversion
_UNITS = {  # factor to SI base
    "m": 1, "km": 1000, "cm": .01, "mm": .001, "mile": 1609.344, "miles": 1609.344, "ft": .3048, "feet": .3048, "inch": .0254,
    "kg": 1, "g": .001, "lb": .45359237, "pound": .45359237,
    "l": 1, "ml": .001, "gallon": 3.785411784,
    "s": 1, "min": 60, "h": 3600, "hour": 3600, "day": 86400,
    "b": 1, "kb": 1024, "mb": 1024 ** 2, "gb": 1024 ** 3, "tb": 1024 ** 4,
}


def unit_converter(value: float, from_unit: str, to_unit: str):
    f, t = from_unit.lower().strip(), to_unit.lower().strip()
    temps = {"c", "celsius", "f", "fahrenheit", "k", "kelvin"}
    if f in temps and t in temps:
        c = value if f[0] == "c" else (value - 32) * 5 / 9 if f[0] == "f" else value - 273.15
        out = c if t[0] == "c" else c * 9 / 5 + 32 if t[0] == "f" else c + 273.15
    else:
        out = value * _UNITS[f] / _UNITS[t]
    return {"value": value, "from": from_unit, "to": to_unit, "result": round(out, 6)}


# ---------------------------------------------------------------- offline encyclopedia search (saved articles)
_KB = None


def _kb():
    global _KB
    if _KB is None:
        _KB = []
        for f in sorted((DATA / "articles").glob("*.html")):
            soup = BeautifulSoup(f.read_text(encoding="utf-8"), "html.parser")
            body = soup.select_one("#mw-content-text") or soup
            for p in body.find_all("p"):
                t = re.sub(r"\[\d+\]", "", p.get_text(" ", strip=True))
                if len(t) > 120:
                    _KB.append((f.stem, t))
    return _KB


def search_knowledge_base(query: str, top_k: int = 3):
    words = set(re.findall(r"[a-z]{3,}", query.lower()))
    scored = []
    for src, para in _kb():
        pw = re.findall(r"[a-z]{3,}", para.lower())
        score = sum(pw.count(w) for w in words) / (1 + len(pw) ** .5)
        if score:
            scored.append((score, src, para))
    scored.sort(reverse=True)
    return {"query": query, "results": [{"source": s, "text": p[:700]} for _, s, p in scored[:top_k]]}


# ---------------------------------------------------------------- notes (an "action" tool with a side effect)
NOTES = OUTPUTS / "agent_notes.json"


def save_note(title: str, content: str):
    notes = json.loads(NOTES.read_text()) if NOTES.exists() else []
    notes.append({"title": title, "content": content, "saved_at": datetime.now().isoformat(timespec="seconds")})
    NOTES.write_text(json.dumps(notes, indent=2))
    return {"status": "saved", "total_notes": len(notes)}


def list_notes():
    return {"notes": json.loads(NOTES.read_text()) if NOTES.exists() else []}


def text_statistics(text: str):
    words = re.findall(r"\b\w+\b", text)
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    return {"characters": len(text), "words": len(words), "sentences": len(sents),
            "avg_word_length": round(sum(map(len, words)) / max(1, len(words)), 2),
            "reading_time_sec": round(len(words) / 3.3)}


def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = {
    "calculator": (calculator, _fn("calculator", "Evaluate a math expression exactly. For percentages write x*p/100 (never use %). Supports + - * / ** % sqrt log sin cos factorial.",
                                   {"expression": {"type": "string", "description": "e.g. '(25*4)+sqrt(81)'"}}, ["expression"])),
    "get_datetime": (get_datetime, _fn("get_datetime", "Get the current date, day of week and time. Default timezone is IST (+5.5).",
                                       {"utc_offset_hours": {"type": "number"}}, [])),
    "unit_converter": (unit_converter, _fn("unit_converter", "Convert between units: length (m, km, cm, mm, mile, ft, inch), mass (kg, g, lb), "
                                           "volume (l, ml, gallon), time (s, min, h, day), data (b, kb, mb, gb, tb), temperature (c, f, k).",
                                           {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}},
                                           ["value", "from_unit", "to_unit"])),
    "search_knowledge_base": (search_knowledge_base, _fn("search_knowledge_base", "Search an offline encyclopedia about AI topics "
                              "(generative AI, autoencoders, VAEs, transformers, LLMs, RAG, prompt engineering, agents).",
                              {"query": {"type": "string"}}, ["query"])),
    "save_note": (save_note, _fn("save_note", "Save a note for the user.",
                                 {"title": {"type": "string"}, "content": {"type": "string"}}, ["title", "content"])),
    "list_notes": (list_notes, _fn("list_notes", "List all notes saved so far.", {}, [])),
    "text_statistics": (text_statistics, _fn("text_statistics", "Count characters, words, sentences and reading time of a text.",
                                             {"text": {"type": "string"}}, ["text"])),
}


def call(name, args):
    fn = TOOLS[name][0]
    try:
        return fn(**(args or {}))
    except Exception as e:
        return {"error": str(e)}
