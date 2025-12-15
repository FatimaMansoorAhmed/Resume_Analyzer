import re
import os
import sys
import pandas as pd
from pandas import DataFrame
from typing import List, Dict, Optional, Set, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import MATCH_THRESHOLD, SELECT_THRESHOLD
from utils.skill_utils import (
    normalize_skill,
    DEFAULT_SKILL_ALIASES,
    load_dataset_skills
)

# ---------- Final Decision Components ----------
def determine_fit(
    score_0_100: float,
    experience_years: Optional[float],
    jd_required_years: Optional[float]
):
    candidate_fit = "Yes" if (score_0_100 / 100.0) >= MATCH_THRESHOLD else "No"

    if jd_required_years is not None and experience_years is not None:
        ratio = min(1.0, experience_years / jd_required_years)
        experience_score = ratio * 100
    elif experience_years is not None:
        experience_score = min(100.0, (experience_years / 5.0) * 100.0)
    else:
        experience_score = 0.0

    final_decision = (
        "Selected"
        if ((score_0_100 / 100.0) >= SELECT_THRESHOLD and experience_score >= 50)
        else "Rejected"
    )

    return candidate_fit, round(experience_score, 1), final_decision


def recommend_missing_skills(
    resume_skills: List[str],
    jd_skills: List[str]
) -> List[str]:
    resume_set = {s.lower() for s in resume_skills}
    jd_set = {s.lower() for s in jd_skills}
    return sorted(jd_set - resume_set)


def strengths_summary(
    resume_skills: List[str],
    experience_years: Optional[float]
) -> str:
    if not resume_skills:
        return "No clear skills extracted."

    top_skills = ", ".join(resume_skills[:6])
    exp = (
        f"{experience_years} years experience"
        if experience_years
        else "Experience not found"
    )
    return f"Top skills: {top_skills}. {exp}."


# ---------- Weak Supervision ----------
def build_skill_vocab_and_aliases(
    dataset_path: str
) -> Tuple[Set[str], Dict[str, str], DataFrame]:

    skill_vocab, df = load_dataset_skills(dataset_path)
    aliases = dict(DEFAULT_SKILL_ALIASES)

    normalized_vocab = set()
    for s in skill_vocab:
        s_norm = normalize_skill(s, aliases)
        if s_norm:
            normalized_vocab.add(s_norm)

    return normalized_vocab, aliases, df
