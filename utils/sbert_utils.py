from sentence_transformers import SentenceTransformer, util
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
from config import SBERT_MODEL_NAME
# ---------- SBERT ----------
def load_sbert(model_name: str = SBERT_MODEL_NAME):
    model = SentenceTransformer(model_name)
    return model

def compute_match_score(sbert_model, resume_text: str, jd_text: str) -> float:
    if not resume_text or not jd_text:
        return 0.0
    emb1 = sbert_model.encode(resume_text, convert_to_tensor=True)
    emb2 = sbert_model.encode(jd_text, convert_to_tensor=True)
    sim = util.pytorch_cos_sim(emb1, emb2).item()  # [-1,1]
    normalized = (sim + 1) / 2  # [0,1]
    score = normalized * 100
    return max(0.0, min(100.0, score))