import re
import os
import pandas as pd
from typing import List, Dict, Optional, Set, Tuple

# Optional fuzzy matching
try:
    from rapidfuzz import fuzz, process as rf_process
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False

# ---------- Constants / Config ----------
BASE_COMMON_SKILLS = {
    "python", "machine learning", "deep learning", "c++", "sql", "docker", "kubernetes",
    "aws", "azure", "react", "nodejs", "mongodb", "tensorflow", "pytorch", "django",
    "computer vision", "ci/cd", "devops", "linux", "data analytics", "nlp"
}

EXPERIENCE_REGEX = re.compile(r'(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years|yrs|year|y)\b', re.IGNORECASE)

EDUCATION_KEYWORDS = [
    "b.tech", "btech", "b.e.", "b.e", "b.sc", "b.sc.", "bca", "mba", "m.tech", "mtech",
    "m.sc", "bachelor", "master", "phd", "ms", "msc"
]
EDUCATION_REGEX = re.compile(r'\b(' + '|'.join([re.escape(k) for k in EDUCATION_KEYWORDS]) + r')\b', re.IGNORECASE)

SKILL_FUZZY_THRESHOLD = 85  # threshold for fuzzy skill matching

# ---------- Dataset-driven skill dictionary ----------
def load_dataset_skills(dataset_path: str) -> Tuple[Set[str], pd.DataFrame]:
    skills = set(BASE_COMMON_SKILLS)
    df = pd.DataFrame()
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        if 'skills' in df.columns:
            for s in df['skills'].dropna().astype(str):
                parts = re.split(r'[;,/]| and |\&', s)
                for token in parts:
                    tok = token.strip().lower()
                    if tok:
                        skills.add(tok)
    return skills, df

# ---------- Skill normalization ----------
DEFAULT_SKILL_ALIASES = {
   'ai': 'artificial intelligence',
  'ml': 'machine learning',
  'dl': 'deep learning',
  'cv': 'computer vision',
  'nlp': 'natural language processing',
  'ds': 'data science',
  'da': 'data analysis',
  'dm': 'data mining',
  'rl': 'reinforcement learning',
  'ann': 'artificial neural network',
  'cnn': 'convolutional neural network',
  'rnn': 'recurrent neural network',
  'lstm': 'long short-term memory',
  'gan': 'generative adversarial network',
  'svm': 'support vector machine',
  'xgboost': 'extreme gradient boosting',
  'rf': 'random forest',
  'py': 'python',
  'js': 'javascript',
  'ts': 'typescript',
  'cpp': 'c++',
  'cs': 'c#',
  'sql': 'structured query language',
  'html': 'hypertext markup language',
  'css': 'cascading style sheets',
  'r': 'r programming language',
  'matlab': 'matrix laboratory',
  'bash': 'bash scripting',
  'sh': 'shell scripting',
  'aws': 'amazon web services',
  'gcp': 'google cloud platform',
  'azure': 'microsoft azure',
  'dbms': 'database management system',
  'etl': 'extract transform load',
  'hdfs': 'hadoop distributed file system',
  'spark': 'apache spark',
  'hadoop': 'apache hadoop',
  'nosql': 'non relational database',
  'api': 'application programming interface',
  'rest': 'representational state transfer',
  'graphql': 'graph query language',
  'k8s': 'kubernetes',
  'ci': 'continuous integration',
  'cd': 'continuous deployment',
  'devops': 'development and operations',
  'git': 'version control system',
  'docker': 'containerization platform',
  'jenkins': 'continuous integration server',
  'bi': 'business intelligence',
  'kpi': 'key performance indicator',
  'roi': 'return on investment',
  'erp': 'enterprise resource planning',
  'crm': 'customer relationship management',
  'mis': 'management information systems',
  'pm': 'project management',
  'pmp': 'project management professional',
  'agile': 'agile methodology',
  'scrum': 'scrum framework',
  'qa': 'quality assurance',
  'qc': 'quality control',
  'ui': 'user interface',
  'ux': 'user experience',
  'tf': 'tensorflow',
  'torch': 'pytorch',
  'sklearn': 'scikit learn',
  'np': 'numpy',
  'pd': 'pandas',
  'plt': 'matplotlib',
  'sns': 'seaborn',
  'flask': 'flask framework',
  'django': 'django framework',
  'react': 'react js',
  'node': 'node js',
  'vue': 'vue js',
  'angular': 'angular framework',
  'cv': 'curriculum vitae',
  'exp': 'experience',
  'edu': 'education',
  'dept': 'department',
  'mgr': 'manager',
  'hr': 'human resources',
  'it': 'information technology',
  'sd': 'software development',
  'ba': 'business analyst',
  'sa': 'system analyst',
  'se': 'software engineer',
  'tl': 'team lead',
  'po': 'product owner',
  'sme': 'subject matter expert',
  'sdlc': 'software development life cycle',
  'oop': 'object oriented programming',
  'tdd': 'test driven development',
    # Add other aliases as needed
}

def normalize_skill(token: str, aliases: Dict[str, str] = DEFAULT_SKILL_ALIASES) -> str:
    t = token.strip().lower()
    t = re.sub(r'[^a-z0-9\+\#\s\.]', '', t)  # remove unwanted punctuation
    return aliases.get(t, t)

# ---------- Fuzzy skill matching ----------
def fuzzy_match_skill_in_text(skill_vocab: Set[str], text: str, threshold: int = SKILL_FUZZY_THRESHOLD) -> List[str]:
    text_l = text.lower()
    found = set()
    if RAPIDFUZZ_AVAILABLE:
        candidates = set([c.strip() for c in re.split(r'[\n,;()\-:]', text_l) if len(c.strip()) >= 2])
        for cand in candidates:
            match = rf_process.extractOne(cand, list(skill_vocab), scorer=fuzz.token_sort_ratio)
            if match and match[1] >= threshold:
                found.add(match[0])
    else:
        for skill in skill_vocab:
            if re.search(r'\b' + re.escape(skill) + r'\b', text_l):
                found.add(skill)
    return sorted(found)

# ---------- Regex-based extraction ----------
def extract_experience_years_from_text(text: str) -> Optional[float]:
    m = EXPERIENCE_REGEX.search(text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    # check patterns like 'worked from 2018 to 2022'
    m2 = re.search(r'(\b20\d{2}\b).{0,25}(\b20\d{2}\b)', text)
    if m2:
        try:
            years = int(m2.group(2)) - int(m2.group(1))
            if years >= 0:
                return float(years)
        except ValueError:
            pass
    return None
def extract_education_from_text(text: str) -> List[str]:
    matches = EDUCATION_REGEX.findall(text.lower())
    return sorted(set([m.upper() for m in matches]))
