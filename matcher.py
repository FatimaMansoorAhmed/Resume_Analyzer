from utils.ner_utils import load_ner_pipeline, run_ner_on_text, group_entities_by_label
from utils.sbert_utils import load_sbert, compute_match_score
from utils.skill_utils import extract_education_from_text, extract_experience_years_from_text,fuzzy_match_skill_in_text, normalize_skill
from utils.decision_utils import determine_fit, recommend_missing_skills, strengths_summary,build_skill_vocab_and_aliases
from config import NER_MODEL_NAME,SBERT_MODEL_NAME,DATASET_PATH
from typing import List, Dict, Set,Optional
import re
class ResumeMatcherAdaptive:
    def __init__(self,
                 ner_model_name: str = NER_MODEL_NAME,
                 sbert_model_name: str = SBERT_MODEL_NAME,
                 dataset_path: str = DATASET_PATH):
        print("Loading / initializing models & dataset...")
        self.ner = load_ner_pipeline(ner_model_name)
        self.sbert = load_sbert(sbert_model_name)
        self.skill_vocab, self.aliases, self.dataset_df = build_skill_vocab_and_aliases(dataset_path)
        print(f"Loaded {len(self.skill_vocab)} skills from BASE + dataset.")
        print("Initialization complete.")

    def process_resume_text(self, resume_text: str) -> Dict:
        ent_list = run_ner_on_text(self.ner, resume_text)
        grouped = group_entities_by_label(ent_list)
        # skills from fuzzy / exact matching using dataset vocab
        found_by_vocab = fuzzy_match_skill_in_text(self.skill_vocab, resume_text)  # normalized vocab
        # normalize found skills via alias map
        found_norm = [normalize_skill(s, self.aliases) for s in found_by_vocab]
        # also mix in common keyword matching
        keyword_found = []
        text_l = resume_text.lower()
        for s in list(self.skill_vocab)[:5000]:  # safe iteration
            if re.search(r'\b' + re.escape(s) + r'\b', text_l):
                keyword_found.append(s)
        combined_skills = sorted(set(found_norm + keyword_found))
        # try to pull misc from NER (model may put things in MISC)
        ner_misc = grouped.get('misc', []) + grouped.get('org', []) + grouped.get('per', [])
        # normalize NER extracted tokens and consider them if they look like skills (heuristic: short words)
        ner_skill_candidates = []
        for t in ner_misc:
            t2 = normalize_skill(t, self.aliases)
            if len(t2) > 1 and not t2.isdigit() and len(t2) <= 40:
                ner_skill_candidates.append(t2)
        # final skill set
        skills_final = sorted(set(combined_skills + ner_skill_candidates))
        # education, experience and cert extraction
        education = extract_education_from_text(resume_text)
        experience_years = extract_experience_years_from_text(resume_text)
        certifications = grouped.get('org', [])  # heuristic
        # job title heuristics: look at first lines or 'job_title' if dataset row present
        job_titles = grouped.get('per', []) + grouped.get('misc', [])
        job_titles = list(dict.fromkeys([jt for jt in job_titles if jt]))
        return {
            "entities": grouped,
            "skills": skills_final,
            "education": education,
            "job_titles": job_titles,
            "experience_years": experience_years,
            "certifications": certifications
        }

    def extract_skills_from_jd(self, jd_text: str) -> List[str]:
        # use same approach: fuzzy match and exact match
        found = fuzzy_match_skill_in_text(self.skill_vocab, jd_text)
        found_norm = [normalize_skill(s, self.aliases) for s in found]
        # also parse explicit lists like "Required: Python, AWS, Docker"
        explicit = []
        for part in re.split(r'Required|Responsibilities|Qualifications|Preferred|Nice-to-have|Required Skills|Skills', jd_text, flags=re.IGNORECASE):
            explicit.append(part)
        # flatten
        jd_skills = sorted(set(found_norm))
        return jd_skills

    def match_resume_to_jd(self, resume_text: str, jd_text: str,
                           jd_required_years: Optional[float] = None,
                           jd_skill_list: Optional[List[str]] = None) -> Dict:
        resume_info = self.process_resume_text(resume_text)
        score = compute_match_score(self.sbert, resume_text, jd_text)
        candidate_fit, experience_score, final_decision = determine_fit(score, resume_info['experience_years'], jd_required_years)
        if jd_skill_list is None:
            jd_skill_list = self.extract_skills_from_jd(jd_text)
        missing_skills = recommend_missing_skills(resume_info['skills'], jd_skill_list)
        strengths = strengths_summary(resume_info['skills'], resume_info['experience_years'])
        return {
            "match_score": round(score,1),
            "candidate_fit": candidate_fit,
            "recommended_missing_skills": missing_skills,
            "strengths_summary": strengths,
            "experience_suitability_score": experience_score,
            "final_decision": final_decision,
            "resume_info": resume_info,
            "jd_skills": jd_skill_list
        }
class ResumeMatcherAdaptive:
    def __init__(self,
                 ner_model_name: str = NER_MODEL_NAME,
                 sbert_model_name: str = SBERT_MODEL_NAME,
                 dataset_path: str = DATASET_PATH):
        print("Loading / initializing models & dataset...")
        self.ner = load_ner_pipeline(ner_model_name)
        self.sbert = load_sbert(sbert_model_name)
        self.skill_vocab, self.aliases, self.dataset_df = build_skill_vocab_and_aliases(dataset_path)
        print(f"Loaded {len(self.skill_vocab)} skills from BASE + dataset.")
        print("Initialization complete.")

    def process_resume_text(self, resume_text: str) -> Dict:
        ent_list = run_ner_on_text(self.ner, resume_text)
        grouped = group_entities_by_label(ent_list)
        # skills from fuzzy / exact matching using dataset vocab
        found_by_vocab = fuzzy_match_skill_in_text(self.skill_vocab, resume_text)  # normalized vocab
        # normalize found skills via alias map
        found_norm = [normalize_skill(s, self.aliases) for s in found_by_vocab]
        # also mix in common keyword matching
        keyword_found = []
        text_l = resume_text.lower()
        for s in list(self.skill_vocab)[:5000]:  # safe iteration
            if re.search(r'\b' + re.escape(s) + r'\b', text_l):
                keyword_found.append(s)
        combined_skills = sorted(set(found_norm + keyword_found))
        # try to pull misc from NER (model may put things in MISC)
        ner_misc = grouped.get('misc', []) + grouped.get('org', []) + grouped.get('per', [])
        # normalize NER extracted tokens and consider them if they look like skills (heuristic: short words)
        ner_skill_candidates = []
        for t in ner_misc:
            t2 = normalize_skill(t, self.aliases)
            if len(t2) > 1 and not t2.isdigit() and len(t2) <= 40:
                ner_skill_candidates.append(t2)
        # final skill set
        skills_final = sorted(set(combined_skills + ner_skill_candidates))
        # education, experience and cert extraction
        education = extract_education_from_text(resume_text)
        experience_years = extract_experience_years_from_text(resume_text)
        certifications = grouped.get('org', [])  # heuristic
        # job title heuristics: look at first lines or 'job_title' if dataset row present
        job_titles = grouped.get('per', []) + grouped.get('misc', [])
        job_titles = list(dict.fromkeys([jt for jt in job_titles if jt]))
        return {
            "entities": grouped,
            "skills": skills_final,
            "education": education,
            "job_titles": job_titles,
            "experience_years": experience_years,
            "certifications": certifications
        }

    def extract_skills_from_jd(self, jd_text: str) -> List[str]:
        # use same approach: fuzzy match and exact match
        found = fuzzy_match_skill_in_text(self.skill_vocab, jd_text)
        found_norm = [normalize_skill(s, self.aliases) for s in found]
        # also parse explicit lists like "Required: Python, AWS, Docker"
        explicit = []
        for part in re.split(r'Required|Responsibilities|Qualifications|Preferred|Nice-to-have|Required Skills|Skills', jd_text, flags=re.IGNORECASE):
            explicit.append(part)
        # flatten
        jd_skills = sorted(set(found_norm))
        return jd_skills

    def match_resume_to_jd(self, resume_text: str, jd_text: str,
                           jd_required_years: Optional[float] = None,
                           jd_skill_list: Optional[List[str]] = None) -> Dict:
        resume_info = self.process_resume_text(resume_text)
        score = compute_match_score(self.sbert, resume_text, jd_text)
        candidate_fit, experience_score, final_decision = determine_fit(score, resume_info['experience_years'], jd_required_years)
        if jd_skill_list is None:
            jd_skill_list = self.extract_skills_from_jd(jd_text)
        missing_skills = recommend_missing_skills(resume_info['skills'], jd_skill_list)
        strengths = strengths_summary(resume_info['skills'], resume_info['experience_years'])
        return {
            "match_score": round(score,1),
            "candidate_fit": candidate_fit,
            "recommended_missing_skills": missing_skills,
            "strengths_summary": strengths,
            "experience_suitability_score": experience_score,
            "final_decision": final_decision,
            "resume_info": resume_info,
            "jd_skills": jd_skill_list
        }
