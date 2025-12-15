
import pdfplumber
from pdf2image import convert_from_bytes
import pytesseract
from typing import List, Dict, Set

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
from config import NER_MODEL_NAME  


# Transformers & SBERT
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from sentence_transformers import SentenceTransformer, util

# Gradio UI
import gradio as gr
# ---------- NER (DistilBERT) ----------
def load_ner_pipeline(model_name: str = NER_MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    ner_pipe = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
    return ner_pipe

def run_ner_on_text(ner_pipe, text: str):
    # For very long text, could split; pipeline handles reasonable length.
    entities = ner_pipe(text)
    for ent in entities:
        ent['entity_group'] = ent.get('entity_group') or ent.get('entity') or ''
    return entities

def group_entities_by_label(entities: List[Dict]) -> Dict[str, List[str]]:
    out = {}
    for ent in entities:
        label = ent['entity_group'].lower()
        out.setdefault(label, []).append(ent['word'])
    # preserving order
    for k, v in out.items():
        seen = set()
        uniq = []
        for w in v:
            w_norm = w.strip()
            if w_norm not in seen:
                seen.add(w_norm)
                uniq.append(w_norm)
        out[k] = uniq
    return out
