"""Hugging Face Transformer helpers used by Labs 3 and 4 (all models are loaded from the local cache)."""
import streamlit as st
import torch

from . import env  # noqa: F401  (sets HF offline flags)

SENTIMENT = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
NER = "dslim/bert-base-NER"
ZERO_SHOT = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
FILL_MASK = "distilbert/distilbert-base-uncased"
TEXT_GEN = "distilbert/distilgpt2"
SUMMARIZER = "sshleifer/distilbart-cnn-12-6"
QA = "distilbert/distilbert-base-cased-distilled-squad"
TRANSLATE = {"Hindi": "Helsinki-NLP/opus-mt-en-hi", "French": "Helsinki-NLP/opus-mt-en-fr",
             "German": "Helsinki-NLP/opus-mt-en-de"}
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"
DETECT = "hustvl/yolos-tiny"
VIDEO_CLS = "MCG-NJU/videomae-base-finetuned-kinetics"

torch.set_num_threads(max(1, torch.get_num_threads()))


def available(model) -> bool:
    """True if the model is fully present in the local Hugging Face cache."""
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(model, local_files_only=True)
    except Exception:
        return False
    from pathlib import Path
    return any(Path(path).glob("*.safetensors")) or any(Path(path).glob("pytorch_model.bin"))


def missing_notice(model) -> bool:
    """Show a friendly note and return True when a model has not been downloaded yet."""
    if available(model):
        return False
    st.warning(f"Model `{model}` isn't downloaded yet. Connect to the internet once and run "
               "`python setup/download_models.py`. After that it works offline.")
    return True


@st.cache_resource(show_spinner="Loading Transformer pipeline from the local cache…")
def pipe(task, model):
    from transformers import pipeline
    return pipeline(task, model=model, device=-1)


@st.cache_resource(show_spinner="Loading seq2seq model from the local cache…")
def seq2seq(model):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    m = AutoModelForSeq2SeqLM.from_pretrained(model).eval()
    return tok, m


def summarize(text, max_len=130, min_len=30, beams=4):
    tok, m = seq2seq(SUMMARIZER)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        out = m.generate(**ids, max_length=max_len, min_length=min_len, num_beams=beams,
                         length_penalty=2.0, no_repeat_ngram_size=3, early_stopping=True)
    return tok.decode(out[0], skip_special_tokens=True).strip()


def translate(text, lang):
    tok, m = seq2seq(TRANSLATE[lang])
    ids = tok(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        out = m.generate(**ids, num_beams=4, max_length=512)
    return tok.decode(out[0], skip_special_tokens=True)


@st.cache_resource(show_spinner="Loading question-answering model…")
def _qa():
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    return AutoTokenizer.from_pretrained(QA), AutoModelForQuestionAnswering.from_pretrained(QA).eval()


def answer(question, context):
    """Extractive QA: pick the span (start, end) with the highest start+end logit."""
    tok, m = _qa()
    enc = tok(question, context, return_tensors="pt", truncation="only_second", max_length=384,
              return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0]
    seq_ids = enc.sequence_ids(0)
    with torch.no_grad():
        out = m(**enc)
    s, e = out.start_logits[0], out.end_logits[0]
    ctx = torch.tensor([i == 1 for i in seq_ids])
    s = s.masked_fill(~ctx, -1e9)
    e = e.masked_fill(~ctx, -1e9)
    scores = s[:, None] + e[None, :]
    scores = torch.triu(scores) - torch.triu(torch.full_like(scores, 1e9), diagonal=30)
    best = int(torch.argmax(scores))
    si, ei = divmod(best, scores.shape[1])
    prob = float(torch.softmax(s, 0)[si] * torch.softmax(e, 0)[ei])
    return context[int(offsets[si][0]):int(offsets[ei][1])], prob
