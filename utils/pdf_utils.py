# Pre-seeded skill set (will be extended by dataset)
import re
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
BASE_COMMON_SKILLS = {
    "python", "machine learning", "deep learning", "c++", "sql", "docker", "kubernetes",
    "aws", "azure", "react", "nodejs", "mongodb", "tensorflow", "pytorch", "django",
    "computer vision", "ci/cd", "devops", "linux", "data analytics", "nlp"
}

EDUCATION_KEYWORDS = [
    "b.tech", "btech", "b.e.", "b.e", "b.sc", "b.sc.", "bca", "mba", "m.tech", "mtech",
    "m.sc", "bachelor", "master", "phd", "ms", "msc"
]

EXPERIENCE_REGEX = re.compile(r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years|yrs|year|y)\b', re.IGNORECASE)
EDUCATION_REGEX = re.compile(r'\b(' + '|'.join([re.escape(k) for k in EDUCATION_KEYWORDS]) + r')\b', re.IGNORECASE)

# Pre-seeded skill set (will be extended by dataset)
BASE_COMMON_SKILLS = {
    "python", "machine learning", "deep learning", "c++", "sql", "docker", "kubernetes",
    "aws", "azure", "react", "nodejs", "mongodb", "tensorflow", "pytorch", "django",
    "computer vision", "ci/cd", "devops", "linux", "data analytics", "nlp"
}

EDUCATION_KEYWORDS = [
    "b.tech", "btech", "b.e.", "b.e", "b.sc", "b.sc.", "bca", "mba", "m.tech", "mtech",
    "m.sc", "bachelor", "master", "phd", "ms", "msc"
]

EXPERIENCE_REGEX = re.compile(r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years|yrs|year|y)\b', re.IGNORECASE)
EDUCATION_REGEX = re.compile(r'\b(' + '|'.join([re.escape(k) for k in EDUCATION_KEYWORDS]) + r')\b', re.IGNORECASE)
# ---------- Utilities: PDF/Text Extraction ----------
def extract_text_from_pdf_bytes(pdf_bytes: bytes, ocr_if_empty: bool = True) -> str:
    texts = []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    texts.append(page_text)
    except Exception:
        texts = []
    joined = "\n".join(texts).strip()
    if joined:
        return joined
    if not ocr_if_empty:
        return ""
    # OCR fallback
    try:
        images = convert_from_bytes(pdf_bytes)
        ocr_texts = []
        for img in images:
            ocr_text = pytesseract.image_to_string(img)
            ocr_texts.append(ocr_text)
        return "\n".join(ocr_texts)
    except Exception:
        return ""