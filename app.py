# ════════════════════════════════════════════════════════════════
# app.py  |  Email Intelligence API
# ════════════════════════════════════════════════════════════════

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

import os
import re
import joblib
import numpy as np
import warnings
import dateparser

from datetime import datetime
from dataclasses import dataclass

import nltk
from nltk.tokenize import sent_tokenize

warnings.filterwarnings("ignore", category=UserWarning)

# ── FASTAPI INIT ─────────────────────────────────────────────────

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── PATHS ────────────────────────────────────────────────────────

SAVE_DIR        = r"C:\Users\sooryajith\Desktop\Downloads\Project"

MODEL_PATH      = os.path.join(
    SAVE_DIR,
    "email_classifier.joblib"
)

VECTORIZER_PATH = os.path.join(
    SAVE_DIR,
    "tfidf_vectorizer.joblib"
)

LGB_PATH        = os.path.join(
    SAVE_DIR,
    "lgb_sentence_ranker.joblib"
)

# ── LOAD MODELS ──────────────────────────────────────────────────

print("Loading sklearn classifier...")
best_model = joblib.load(MODEL_PATH)

print("Loading vectorizer...")
vectorizer = joblib.load(VECTORIZER_PATH)

print("Loading LightGBM...")
lgb_model = joblib.load(LGB_PATH)

print("All models loaded successfully ✅")

nltk.download('punkt', quiet=True)

# ── CONSTANTS ────────────────────────────────────────────────────

IMPORTANT_KEYWORDS = [
    "submit", "deadline", "report", "meeting",
    "review", "complete", "send", "update"
]

URGENCY_WORDS = [
    "urgent",
    "asap",
    "immediately"
]

FILLER_PHRASES_STARTSWITH = (
    "hi ", "hello ", "dear ",
    "thanks", "thank you",
    "regards", "best regards",
    "good morning", "good afternoon",
    "good evening",
    "hope you are", "hope you're",
    "looking forward", "have a great",
    "as discussed", "hope this helps",
    "please feel free"
)

FILLER_PHRASES_EXACT = (
    "hi", "hello", "thanks",
    "regards", "best",
    "cheers", "noted",
    "ok", "okay"
)

# ── FILLER DETECTOR ──────────────────────────────────────────────

def is_filler(sentence: str) -> bool:

    lower = sentence.lower().strip()

    if lower in FILLER_PHRASES_EXACT:
        return True

    if any(
        lower.startswith(p)
        for p in FILLER_PHRASES_STARTSWITH
    ):

        if len(sentence.split()) < 12:
            return True

    return False

# ── CLEAN EMAIL TEXT ─────────────────────────────────────────────

def clean_email_text(text):

    if not isinstance(text, str):
        return ""

    text = text.lower()

    text = re.sub(r'\S+@\S+', ' ', text)

    text = re.sub(
        r'http\S+|www\S+',
        ' ',
        text
    )

    text = re.sub(
        r'[^a-z\s]',
        ' ',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    return text

# ── DEADLINE FLAG ────────────────────────────────────────────────

def has_deadline_fast(sentence: str) -> int:

    sentence = sentence.lower()

    patterns = [

        r"\b\d{1,2}\s?(am|pm)\b",

        r"\b\d{1,2}:\d{2}\b",

        r"\b(today|tomorrow|tonight)\b",

        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",

        r"\bdeadline\b",

        r"\bbefore\b"
    ]

    return int(any(
        re.search(p, sentence)
        for p in patterns
    ))

# ── DEADLINE EXTRACTOR ───────────────────────────────────────────

def extract_deadline(sentence: str):

    lower = sentence.lower()

    trigger_patterns = [

        r"by\s(.+?)(?:\.|,|$)",

        r"before\s(.+?)(?:\.|,|$)",

        r"due\s(?:on\s)?(.+?)(?:\.|,|$)",

        r"deadline[:\s]+(.+?)(?:\.|,|$)",

        r"submit\s(?:by|before|on)\s(.+?)(?:\.|,|$)",

        r"no later than\s(.+?)(?:\.|,|$)"
    ]

    for pattern in trigger_patterns:

        match = re.search(pattern, lower)

        if match:

            candidate = match.group(1).strip()

            parsed = dateparser.parse(

                candidate,

                settings={

                    'PREFER_DATES_FROM': 'future',

                    'RETURN_AS_TIMEZONE_AWARE': False
                }
            )

            if parsed:
                return parsed

    return dateparser.parse(

        sentence,

        settings={

            'PREFER_DATES_FROM': 'future',

            'RETURN_AS_TIMEZONE_AWARE': False
        }
    )

# ── FEATURE EXTRACTOR ────────────────────────────────────────────

def extract_features(
    sentence,
    position,
    deadline=None
):

    lower = sentence.lower()

    now = datetime.now()

    tfidf_vec = vectorizer.transform(
        [sentence]
    ).toarray()[0]

    top_tfidf = np.sort(tfidf_vec)[-20:]

    length = len(sentence.split())

    keyword_count = sum(
        1 for kw in IMPORTANT_KEYWORDS
        if kw in lower
    )

    urgency = int(any(
        uw in lower
        for uw in URGENCY_WORDS
    ))

    has_number = int(any(
        c.isdigit()
        for c in sentence
    ))

    has_deadline = has_deadline_fast(
        sentence
    )

    hours_left = (

        (deadline - now).total_seconds() / 3600

        if deadline else -1
    )

    return list(top_tfidf) + [

        length,

        keyword_count,

        urgency,

        position,

        has_number,

        has_deadline,

        hours_left
    ]

# ── TASK DATACLASS ───────────────────────────────────────────────

@dataclass
class Task:

    sentence: str

    score: float

    deadline: Optional[datetime] = None

    priority: int = 0

# ── TASK PRIORITIZER ─────────────────────────────────────────────

def prioritize_tasks(tasks):

    now = datetime.now()

    def sort_key(t):

        if t.deadline:

            return (

                0,

                (t.deadline - now)
                .total_seconds() / 3600
            )

        return (1, -t.score)

    sorted_tasks = sorted(
        tasks,
        key=sort_key
    )

    for i, task in enumerate(sorted_tasks):

        task.priority = i + 1

    return sorted_tasks

# ── SUMMARY GENERATOR ────────────────────────────────────────────

def intelligent_email_parser(
    email_text,
    top_k=5
):

    sentences = sent_tokenize(
        str(email_text)
    )

    sentence_scores = []

    for i, sent in enumerate(sentences):

        clean_sent = sent.strip()

        if len(clean_sent) < 10:
            continue

        if is_filler(clean_sent):
            continue

        deadline = extract_deadline(
            clean_sent
        )

        features = extract_features(
            clean_sent,
            i,
            deadline
        )

        features = np.array(
            [features],
            dtype=np.float32
        )

        score = lgb_model.predict_proba(
            features
        )[0][1]

        sentence_scores.append(
            (clean_sent, score, i)
        )

    if not sentence_scores:
        return ""

    sentence_scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    total = len(sentence_scores)

    dynamic_k = max(
        top_k,
        min(total, int(total * 0.6))
    )

    SCORE_THRESHOLD = 0.35

    top_sentences = [

        s for s in sentence_scores[:dynamic_k]

        if s[1] >= SCORE_THRESHOLD
    ]

    if not top_sentences:
        top_sentences = sentence_scores[:3]

    ordered = sorted(
        top_sentences,
        key=lambda x: x[2]
    )

    return " ".join([
        s[0] for s in ordered
    ])

# ── TASK EXTRACTOR ───────────────────────────────────────────────

def extract_tasks_with_deadlines(
    email_text
):

    sentences = sent_tokenize(
        str(email_text)
    )

    tasks = []

    for i, sent in enumerate(sentences):

        clean = sent.strip()

        if len(clean) < 10:
            continue

        if is_filler(clean):
            continue

        lower = clean.lower()

        keyword_hits = sum(
            1 for kw in IMPORTANT_KEYWORDS
            if kw in lower
        )

        urgency_hits = sum(
            1 for uw in URGENCY_WORDS
            if uw in lower
        )

        score = 0

        score += min(keyword_hits * 2, 6)

        score += urgency_hits * 3

        score += 2 if any(
            c.isdigit()
            for c in clean
        ) else 0

        score += 3 if has_deadline_fast(clean) else 0

        score += 1 if len(clean.split()) >= 6 else 0

        score += 1 if "?" not in clean else 0

        if score < 2:
            continue

        deadline = extract_deadline(clean)

        tasks.append(

            Task(
                sentence=clean,
                score=score,
                deadline=deadline
            )
        )

    return prioritize_tasks(tasks)

# ── MAIN PIPELINE ────────────────────────────────────────────────

def classify_and_summarize(email_text):

    cleaned = clean_email_text(
        email_text
    )

    X = vectorizer.transform([cleaned])

    prediction = best_model.predict(X)[0]

    if hasattr(
        best_model,
        "predict_proba"
    ):

        probs = best_model.predict_proba(X)[0]

        confidence = float(np.max(probs))

    else:

        confidence = 1.0

    # ── WORK EMAIL ─────────────────────────

    if prediction == 1:

        summary = intelligent_email_parser(
            email_text
        )

        tasks = extract_tasks_with_deadlines(
            email_text
        )

        now = datetime.now()

        tasks_output = []

        for t in tasks:

            overdue = bool(
                t.deadline and t.deadline < now
            )

            deadline_str = (

                t.deadline.strftime(
                    "%Y-%m-%d %H:%M"
                )

                if t.deadline else None
            )

            tasks_output.append({

                "priority": t.priority,

                "task": t.sentence,

                "deadline": deadline_str,

                "is_overdue": overdue
            })

        return {

            "label": "Work",

            "confidence": confidence,

            "summary": summary,

            "tasks": tasks_output
        }

    # ── PERSONAL EMAIL ─────────────────────

    else:

        return {

            "label": "Personal",

            "confidence": confidence,

            "summary": email_text,

            "tasks": []
        }

# ── REQUEST / RESPONSE SCHEMAS ───────────────────────────────────

class EmailRequest(BaseModel):

    text: str


class TaskItem(BaseModel):

    priority: int

    task: str

    deadline: Optional[str]

    is_overdue: bool


class EmailResponse(BaseModel):

    label: str

    confidence: float

    summary: str

    tasks: List[TaskItem]

# ── ROUTES ───────────────────────────────────────────────────────

@app.post(
    "/classify",
    response_model=EmailResponse
)

async def classify_email(
    req: EmailRequest
):

    return classify_and_summarize(
        req.text
    )

@app.get("/")

def root():

    return {

        "message":
        "Gmail AI Assistant Backend Running"
    }

@app.get("/health")

def health():

    return {

        "status": "healthy",

        "models_loaded": True
    }

# ── RUN ──────────────────────────────────────────────────────────

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8001
    )