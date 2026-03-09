# parse_pdfs.py
import pdfplumber
import re

Q_LINE_RE = re.compile(r"(?i)^\s*Q\s*(\d+)[\).:\s-]+(.+?)(?:\((\s*\d+)\s*marks?\))?\s*$")
ANS_RE = re.compile(r"(?i)^\s*Q\s*(\d+)[\).:\s-]+(.+)$")

def extract_text_from_filelike(filelike):
    """
    Accepts a Streamlit UploadedFile or any file-like object opened in binary mode.
    Returns full concatenated text.
    """
    filelike.seek(0)
    texts = []
    with pdfplumber.open(filelike) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                texts.append(t)
    return "\n".join(texts)

def extract_text_from_path(path):
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                texts.append(t)
    return "\n".join(texts)

def parse_questions_from_text(text):
    """
    Parse question paper lines into dict: Qid -> {question, max_marks}
    Expects lines like: Q1. What is X? (5 marks)  OR Q1: ... (5)
    """
    questions = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        m = Q_LINE_RE.match(line.strip())
        if m:
            qnum = m.group(1)
            body = m.group(2).strip()
            marks = int(m.group(3)) if m.group(3) else 0
            questions[f"Q{qnum}"] = {"question": body, "max_marks": marks}
    return questions

def parse_answers_from_text(text):
    """
    Parse answers from a model or student answer PDF.
    Supports multi-line answers: each new 'Qn' starts a new answer.
    Returns dict Qid -> answer_text
    """
    answers = {}
    current_q = None
    current_chunks = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = ANS_RE.match(line.strip())
        if m:
            if current_q:
                answers[current_q] = " ".join(current_chunks).strip()
            current_q = f"Q{m.group(1)}"
            current_chunks = [m.group(2).strip()]
        else:
            if current_q:
                current_chunks.append(line.strip())
    if current_q:
        answers[current_q] = " ".join(current_chunks).strip()
    return answers
