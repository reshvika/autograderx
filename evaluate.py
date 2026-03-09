# evaluate.py
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def preprocess_text(text: str) -> str:
    """Basic preprocessing: lowercase, remove special chars."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())

def tfidf_similarity(ans1: str, ans2: str) -> float:
    """Compute cosine similarity between two answers using TF-IDF."""
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([ans1, ans2])
    sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return float(sim)

def keyword_overlap(student_ans: str, model_ans: str) -> float:
    """Compute keyword overlap ratio between student and model answers."""
    s_tokens = set(student_ans.split())
    m_tokens = set(model_ans.split())
    if not m_tokens:
        return 0.0
    return len(s_tokens & m_tokens) / len(m_tokens)

def length_score(student_ans: str, model_ans: str) -> float:
    """Score based on ratio of student length to model length (capped at 1)."""
    if len(model_ans.split()) == 0:
        return 0.0
    ratio = len(student_ans.split()) / len(model_ans.split())
    return min(ratio, 1.0)

def evaluate_answer(student_ans: str, model_ans: str, max_marks: int) -> float:
    """Combine TF-IDF similarity, keyword overlap, and length score to assign marks."""
    student_ans = preprocess_text(student_ans)
    model_ans = preprocess_text(model_ans)

    if not student_ans.strip():
        return 0.0

    sim = tfidf_similarity(student_ans, model_ans)
    overlap = keyword_overlap(student_ans, model_ans)
    length = length_score(student_ans, model_ans)

    final_score = (0.5 * sim + 0.3 * overlap + 0.2 * length) * max_marks
    return round(final_score, 2)
