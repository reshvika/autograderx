# app.py
import streamlit as st
import os
import pandas as pd
import pickle
from parse_pdfs import extract_text_from_filelike, extract_text_from_path, parse_questions_from_text, parse_answers_from_text
from sklearn.metrics import mean_absolute_error
from scipy.stats import pearsonr
from evaluate import evaluate_answer

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

st.set_page_config(page_title="AutoGrader+", layout="wide")
st.title("AutoGrader+ — PDF-based Automated Grading")

st.markdown("""
Upload:
- **Question paper PDF** (lines like `Q1. Question text (5 marks)` or `Q1: ... (5)`),  
- **Model answer PDF** (per-question model answers prefixed `Qn:`),  
- **Student answer PDFs** (one or many, prefixed `Qn:`).
""")

col1, col2 = st.columns(2)
with col1:
    qfile = st.file_uploader("Question Paper (PDF)", type="pdf", key="qfile")
    model_file = st.file_uploader("Model Answers (PDF)", type="pdf", key="mfile")
with col2:
    student_files = st.file_uploader("Student Answer PDFs (multiple)", type="pdf", accept_multiple_files=True, key="sfiles")
    teacher_csv = st.file_uploader("Optional: Teacher marks CSV (student_file,question_id,teacher_marks)", type="csv", key="tcsv")

# Auto model selection: use SBERT if available, else TF-IDF
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    mode = "SBERT"
except ImportError:
    mode = "TF-IDF"

# Keep regression disabled unless you later want to enable it automatically
reg_model = None

# Still allow teacher to set default marks per question
default_max = st.sidebar.number_input("Default marks per question if missing", min_value=1, value=10)


default_max = st.sidebar.number_input("Default marks per question if missing", min_value=1, value=10)

if st.button("Run Autograder"):
    if not qfile:
        st.error("Please upload the question paper PDF.")
        st.stop()
    if not model_file:
        st.error("Please upload the model answers PDF.")
        st.stop()
    if not student_files:
        st.error("Please upload at least one student answer PDF.")
        st.stop()

    # Parse question paper
    qtext = extract_text_from_filelike(qfile)
    questions = parse_questions_from_text(qtext)
    if not questions:
        st.warning("No questions parsed from question paper. Make sure lines start with 'Qn'.")
    for qid, meta in questions.items():
        if not meta.get("max_marks"):
            meta["max_marks"] = default_max

    # Parse model answers
    mtext = extract_text_from_filelike(model_file)
    model_answers = parse_answers_from_text(mtext)
    if not model_answers:
        st.warning("No model answers parsed. Ensure model answers use 'Qn:' prefixes.")

    flat_rows = []
    summaries = []

    for up in student_files:
        up.seek(0)
        s_text = extract_text_from_filelike(up)
        student_name = up.name
        stud_answers = parse_answers_from_text(s_text)

        # canonical keys
        qkeys = list(questions.keys()) if questions else sorted(set(list(model_answers.keys()) + list(stud_answers.keys())))

        total_awarded = 0.0
        total_max = 0.0

        for qid in qkeys:
            qmeta = questions.get(qid, {"question": "", "max_marks": default_max})
            maxm = qmeta.get("max_marks", default_max)
            model_ans = model_answers.get(qid, "")
            stud_ans = stud_answers.get(qid, "")

            marks, feats = evaluate_answer(model_ans, stud_ans, maxm,
                                             mode=("Regression" if mode.startswith("Regression") else mode),
                                             regression_model=reg_model if mode.startswith("Regression") else None)
            total_awarded += marks
            total_max += maxm

            flat_rows.append({
                "student_file": student_name,
                "question_id": qid,
                "question_text": qmeta.get("question", ""),
                "model_answer": model_ans,
                "student_answer": stud_ans,
                "max_marks": maxm,
                "marks_awarded": marks,
                "tfidf_sim": feats["tfidf_sim"],
                "sbert_sim": feats["sbert_sim"],
                "kw_overlap": feats["kw_overlap"],
                "answer_length": feats["length"]
            })

        summaries.append({
            "student_file": student_name,
            "total_awarded": round(total_awarded, 2),
            "total_max": round(total_max, 2),
            "percentage": round((total_awarded / total_max) * 100 if total_max else 0.0, 2)
        })

    df_flat = pd.DataFrame(flat_rows)
    df_sum = pd.DataFrame(summaries)

    # Save CSV + HTML to data/
    csv_path = os.path.join(DATA_DIR, "class_report.csv")
    html_path = os.path.join(DATA_DIR, "class_report.html")
    df_flat.to_csv(csv_path, index=False)
    # Simple HTML
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("<html><head><meta charset='utf-8'><title>AutoGrader+ Report</title></head><body>")
        f.write("<h1>Class Report</h1>")
        for s in summaries:
            f.write(f"<h2>{s['student_file']}: {s['total_awarded']} / {s['total_max']} ({s['percentage']}%)</h2><ul>")
            for _, r in df_flat[df_flat.student_file == s["student_file"]].iterrows():
                f.write(f"<li>{r['question_id']}: {r['marks_awarded']} / {r['max_marks']} (tfidf={r['tfidf_sim']:.3f}, sbert={r['sbert_sim']:.3f})</li>")
            f.write("</ul>")
        f.write("</body></html>")

    st.success(f"Grading complete — report saved to {csv_path} and {html_path}")

    st.subheader("Per-question results (flat)")
    st.dataframe(df_flat[["student_file", "question_id", "marks_awarded", "max_marks", "tfidf_sim", "sbert_sim", "kw_overlap"]])

    st.subheader("Per-student summary")
    st.dataframe(df_sum)

    st.download_button("Download CSV report", data=open(csv_path, "rb"), file_name="class_report.csv", mime="text/csv")
    st.download_button("Download HTML report", data=open(html_path, "rb"), file_name="class_report.html", mime="text/html")

    # Fairness metrics
    if teacher_csv:
        try:
            tdf = pd.read_csv(teacher_csv)
            merged = df_flat.merge(tdf, how="inner", on=["student_file", "question_id"])
            if not merged.empty:
                mae = mean_absolute_error(merged["teacher_marks"], merged["marks_awarded"])
                corr = None
                try:
                    corr, _ = pearsonr(merged["teacher_marks"], merged["marks_awarded"])
                except Exception:
                    corr = None
                st.subheader("Fairness metrics (vs teacher marks)")
                st.write(f"MAE: {mae:.3f}")
                st.write(f"Pearson correlation: {corr if corr is not None else 'N/A'}")
            else:
                st.info("No matching rows between grader results and teacher CSV (check columns names).")
        except Exception as e:
            st.error(f"Failed to read teacher CSV: {e}")
