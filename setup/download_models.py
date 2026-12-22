"""Run ONCE while online. Caches every Hugging Face model the labs use."""
from huggingface_hub import snapshot_download

MODELS = [
    # Lab 3 - NLP subtasks
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "dslim/bert-base-NER",
    "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
    "distilbert/distilbert-base-uncased",
    "distilbert/distilgpt2",
    "sshleifer/distilbart-cnn-12-6",
    "distilbert/distilbert-base-cased-distilled-squad",
    "Helsinki-NLP/opus-mt-en-hi",
    "Helsinki-NLP/opus-mt-en-fr",
    "Helsinki-NLP/opus-mt-en-de",
    # Lab 4 - GenAI applications
    "depth-anything/Depth-Anything-V2-Small-hf",
    "hustvl/yolos-tiny",
    "MCG-NJU/videomae-base-finetuned-kinetics",
    # Lab 8 - RAG embeddings
    "sentence-transformers/all-MiniLM-L6-v2",
]
SKIP = ["*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*", "rust_model*", "*.onnx", "onnx/*", "openvino/*", "coreml/*"]

for m in MODELS:
    try:
        snapshot_download(m, ignore_patterns=SKIP)
        print("OK  ", m, flush=True)
    except Exception as e:
        print("FAIL", m, e, flush=True)
