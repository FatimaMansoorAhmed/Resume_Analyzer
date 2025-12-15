# Standard library
import re
from typing import List, Dict, Set, Optional

# Gradio
import gradio as gr

# Your project modules
from matcher import ResumeMatcherAdaptive
from utils.pdf_utils import extract_text_from_pdf_bytes
from config import NER_MODEL_NAME, SBERT_MODEL_NAME, DATASET_PATH

# ---------- Gradio App ----------
def build_gradio_app(matcher: ResumeMatcherAdaptive):

    def process_upload(file_bytes, job_description, jd_required_years_text):
        if file_bytes is None:
            return {"error": "Please upload a resume PDF."}

        resume_text = extract_text_from_pdf_bytes(file_bytes, ocr_if_empty=True)
        if not resume_text:
            resume_text = ""

        jd_req = None
        if jd_required_years_text:
            m = re.search(r'(\d+(?:\.\d+)?)', jd_required_years_text)
            if m:
                jd_req = float(m.group(1))

        result = matcher.match_resume_to_jd(resume_text, job_description, jd_req)

        display = {
            "Match Score (0-100)": result["match_score"],
            "Candidate Fit (Yes/No)": result["candidate_fit"],
            "Recommended Missing Skills": ", ".join(result["recommended_missing_skills"]) or "None detected",
            "Strengths Summary": result["strengths_summary"],
            "Experience Suitability Score (0-100)": result["experience_suitability_score"],
            "Final Decision": result["final_decision"],
            "Extracted Skills": ", ".join(result["resume_info"]["skills"]) or "None",
            "Extracted Education": ", ".join(result["resume_info"]["education"]) or "None",
            "Extracted Experience (years)": result["resume_info"]["experience_years"] or "Not found",
        }

        return display


    # ---------- Gradio UI ----------
    with gr.Blocks() as demo:
        gr.Markdown("# Adaptive Resume ↔ Job Description Matcher")

        gr.Markdown("### Upload a resume and paste a job description")

        resume_file = gr.File(label="Upload Resume (PDF)", file_count="single", type="binary")
        jd_text = gr.Textbox(lines=6, label="Job Description (paste here)")
        jd_years = gr.Textbox(lines=1, label="Job required experience (optional)")

        run_btn = gr.Button("Run Match")
        output = gr.JSON(label="Result Summary")

        run_btn.click(
            fn=process_upload,
            inputs=[resume_file, jd_text, jd_years],
            outputs=[output]
        )

        gr.Markdown("""
        ### Notes
        - Uses SBERT for semantic matching.
       
        - Real-time resume scoring only.
        """)

    return demo
# ---------- Main ----------
if __name__ == "__main__":
    # Prepare matcher
    matcher = ResumeMatcherAdaptive(ner_model_name=NER_MODEL_NAME, sbert_model_name=SBERT_MODEL_NAME, dataset_path=DATASET_PATH)
    app = build_gradio_app(matcher)
app.launch(server_name="0.0.0.0", server_port=7860, share=True)