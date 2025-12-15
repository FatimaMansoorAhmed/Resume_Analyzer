
import re
import os
import io
import math
import json
import time
import string
import pandas as pd
from typing import List, Dict, Optional, Tuple, Set
# PDF text extraction & OCR
import pdfplumber
from pdf2image import convert_from_bytes
import pytesseract

# Transformers & SBERT
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from sentence_transformers import SentenceTransformer, util

# Gradio UI
import gradio as gr

# Optional fuzzy matching (fast). If not installed, we fall back to simple substring matching.
try:
    from rapidfuzz import fuzz, process as rf_process
    RAPIDFUZZ_AVAILABLE = True
except Exception:
    RAPIDFUZZ_AVAILABLE = False

# PDF text extraction & OCR
import pdfplumber
from pdf2image import convert_from_bytes
import pytesseract

# Transformers & SBERT
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from sentence_transformers import SentenceTransformer, util

# Gradio UI
import gradio as gr

# Optional fuzzy matching (fast). If not installed, we fall back to simple substring matching.
try:
    from rapidfuzz import fuzz, process as rf_process
    RAPIDFUZZ_AVAILABLE = True
except Exception:
    RAPIDFUZZ_AVAILABLE = False

# ---------- CONFIG ----------
NER_MODEL_NAME = "dslim/bert-base-NER"
SBERT_MODEL_NAME = "all-mpnet-base-v2"   # high accuracy; change to paraphrase-MiniLM-L6-v2 for speed
DATASET_PATH = "data/resume_dataset_15000.csv"     # your provided dataset CSV
MATCH_THRESHOLD = 0.60   # 0-1 threshold for Candidate Fit
SELECT_THRESHOLD = 0.70  # 0-1 threshold for auto-Select
SKILL_FUZZY_THRESHOLD = 85  # if using rapidfuzz, percent similarity to consider a match
