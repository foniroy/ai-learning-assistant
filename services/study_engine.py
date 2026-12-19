from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from typing import Any

from services.rag_service import tokenize


def evaluate_quiz_submission(
    quiz: dict[str, Any],
    user_answers: dict[str, str],
) -> dict[str, Any]:
    """
    Evaluate MCQs strictly and grade short/broad answers via keyword & semantic overlap.
    Produces per-question feedback, topic accuracy breakdown, and adaptive next difficulty.
    """
    questions = quiz.get("questions", [])
    results: list[dict[str, Any]] = []
    topic_stats: dict[str, dict[str, int]] = {}
    total_score = 0.0

    for q in questions:
        qid = q["id"]
        qtype = q.get("type", "mcq")
        topic = q.get("topic", "General")
        submitted = (user_answers.get(qid) or "").strip()
        correct = (q.get("correct_answer") or "").strip()

        if qtype == "mcq":
            is_correct = submitted.lower() == correct.lower() and bool(submitted)
            earned = 1.0 if is_correct else 0.0
            feedback = (
                "Correct! Well done."
                if is_correct
                else f"Incorrect. The right answer is '{correct}'."
            )
        else:
            keywords = [k.lower() for k in q.get("keywords", []) if k]
            if not keywords:
                keywords = tokenize(correct)[:5]
            sub_tokens = set(tokenize(submitted))
            if not submitted:
                earned = 0.0
                is_correct = False
                feedback = "No answer submitted."
            elif keywords:
                matched = [k for k in keywords if k in sub_tokens or k in submitted.lower()]
                ratio = len(matched) / len(keywords)
                earned = round(min(1.0, ratio * 1.15), 2)
                is_correct = earned >= 0.6
                missing = [k for k in keywords if k not in matched]
                feedback = (
                    f"Matched {len(matched)}/{len(keywords)} key concepts ({', '.join(matched) or 'none'})."
                    + (f" Consider also mentioning: {', '.join(missing[:3])}." if missing else "")
                )
            else:
                earned = 0.7 if len(submitted.split()) >= 5 else 0.3
                is_correct = earned >= 0.6
                feedback = "Evaluated based on response completeness."

        total_score += earned
        bucket = topic_stats.setdefault(topic, {"correct": 0, "total": 0})
        bucket["total"] += 1
        if is_correct:
            bucket["correct"] += 1

        results.append(
            {
                "id": qid,
                "type": qtype,
                "topic": topic,
                "question": q["question"],
                "submitted": submitted,
                "correct_answer": correct,
                "is_correct": is_correct,
                "score": earned,
                "feedback": feedback,
                "explanation": q.get("explanation", ""),
                "source_ref": q.get("source_ref", ""),
            }
        )

    total_q = max(len(questions), 1)
    percentage = round((total_score / total_q) * 100, 1)

    weak_topics = [
        {
            "topic": t,
            "accuracy": round((s["correct"] / s["total"]) * 100, 1),
            "correct": s["correct"],
            "total": s["total"],
        }
        for t, s in topic_stats.items()
        if (s["correct"] / s["total"]) < 0.7
    ]

    if percentage >= 85:
        next_difficulty = "hard"
    elif percentage >= 60:
        next_difficulty = "medium"
    else:
        next_difficulty = "easy"

    return {
        "quiz_id": quiz.get("quiz_id"),
        "subject": quiz.get("subject", "General"),
        "total_questions": len(questions),
        "raw_score": round(total_score, 2),
        "percentage": percentage,
        "next_adaptive_difficulty": next_difficulty,
        "weak_topics": weak_topics,
        "topic_breakdown": [
            {
                "topic": t,
                "accuracy": round((s["correct"] / s["total"]) * 100, 1),
                "correct": s["correct"],
                "total": s["total"],
            }
            for t, s in topic_stats.items()
        ],
        "results": results,
    }


def analyze_past_papers(texts: list[str]) -> dict[str, Any]:
    """
    Analyze previous question papers (from PDFs or pasted text) to spot frequent topics,
    question marks/patterns, and prioritized study recommendations.
    """
    combined = "\n".join(t for t in texts if t.strip())
    if not combined.strip():
        return {
            "total_questions_detected": 0,
            "frequent_topics": [],
            "question_types": {},
            "recommendations": ["Paste past exam questions or upload past paper PDFs to analyze."],
        }

    # Split into likely question lines
    lines = [
        ln.strip()
        for ln in re.split(r"\n+", combined)
        if len(ln.strip()) >= 12
    ]
    question_lines = [
        ln
        for ln in lines
        if "?" in ln
        or re.match(r"^(\d+[\.\)]|[a-zA-Z][\.\)]|Q\d+)", ln)
        or any(
            verb in ln.lower()
            for verb in ("explain", "define", "derive", "calculate", "compare", "discuss", "prove", "what is", "why", "how")
        )
    ]
    if not question_lines:
        question_lines = lines

    # Count recurring n-grams & topic keywords
    token_counts: Counter[str] = Counter()
    bigram_counts: Counter[str] = Counter()
    for q in question_lines:
        toks = [t for t in tokenize(q) if len(t) > 3]
        token_counts.update(set(toks))
        for a, b in zip(toks, toks[1:]):
            bigram_counts[f"{a} {b}"] += 1

    frequent_topics = [
        {"topic": word.title(), "frequency": cnt, "priority": "High" if cnt >= 3 else "Medium"}
        for word, cnt in token_counts.most_common(10)
    ]
    top_phrases = [
        {"phrase": phrase.title(), "frequency": cnt}
        for phrase, cnt in bigram_counts.most_common(5)
        if cnt >= 2
    ]

    q_patterns = {
        "Conceptual / Definition": sum(
            1 for q in question_lines if any(w in q.lower() for w in ("define", "what is", "state"))
        ),
        "Analytical / Broad": sum(
            1 for q in question_lines if any(w in q.lower() for w in ("explain", "discuss", "compare", "analyze"))
        ),
        "Problem Solving / Derivation": sum(
            1 for q in question_lines if any(w in q.lower() for w in ("calculate", "solve", "derive", "find", "prove"))
        ),
    }

    recs = []
    if frequent_topics:
        top3 = ", ".join(t["topic"] for t in frequent_topics[:3])
        recs.append(f"Prioritize high-frequency topics: {top3}.")
    dominant_style = max(q_patterns.items(), key=lambda kv: kv[1])[0]
    recs.append(f"Most common question style: {dominant_style} — practice timed responses accordingly.")

    return {
        "total_questions_detected": len(question_lines),
        "frequent_topics": frequent_topics,
        "top_phrases": top_phrases,
        "question_types": q_patterns,
        "recommendations": recs,
    }


def generate_study_plan(
    subjects: list[str],
    exam_date: str,
    daily_hours: float = 3.0,
    weak_topics: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a personalized 7-day / pre-exam study schedule prioritizing weak topics."""
    subjects = [s.strip() for s in subjects if s.strip()] or ["Core Subject"]
    weak_topics = [w.strip() for w in (weak_topics or []) if w.strip()]
    daily_hours = max(0.5, min(float(daily_hours), 14.0))

    today = dt.date.today()
    days_until_exam = 7
    if exam_date:
        try:
            target = dt.date.fromisoformat(exam_date)
            days_until_exam = max(1, (target - today).days)
        except ValueError:
            days_until_exam = 7

    plan_days = min(7, days_until_exam)
    schedule: list[dict[str, Any]] = []

    for offset in range(plan_days):
        day_date = today + dt.timedelta(days=offset)
        subj = subjects[offset % len(subjects)]
        weak_focus = weak_topics[offset % len(weak_topics)] if weak_topics else None

        focus_mins = int(daily_hours * 60)
        block1 = max(25, int(focus_mins * 0.45))
        block2 = max(25, int(focus_mins * 0.35))
        block3 = max(15, focus_mins - block1 - block2)

        tasks = [
            {
                "title": f"{subj}: Deep Concept Study" + (f" (Focus: {weak_focus})" if weak_focus else ""),
                "minutes": block1,
                "type": "study",
            },
            {
                "title": f"{subj}: Timed Practice Quiz & Error Review",
                "minutes": block2,
                "type": "practice",
            },
            {
                "title": "Flashcards & Spaced Repetition Recap",
                "minutes": block3,
                "type": "revision",
            },
        ]
        schedule.append(
            {
                "date": day_date.isoformat(),
                "day_label": day_date.strftime("%a, %b %d"),
                "subject": subj,
                "tasks": tasks,
            }
        )

    return {
        "days_until_exam": days_until_exam,
        "daily_hours": daily_hours,
        "schedule": schedule,
    }


def build_revision_schedule(quiz_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Build a smart spaced-repetition revision schedule (1d, 3d, 7d, 14d intervals)
    from quiz history stored in browser storage.
    """
    today = dt.date.today()
    topic_scores: dict[str, list[float]] = {}
    for entry in quiz_history:
        subj = entry.get("subject") or "General"
        pct = float(entry.get("percentage", 0))
        topic_scores.setdefault(subj, []).append(pct)
        for wt in entry.get("weak_topics", []):
            tname = wt.get("topic")
            if tname:
                topic_scores.setdefault(tname, []).append(float(wt.get("accuracy", 50)))

    schedule: list[dict[str, Any]] = []
    for topic, scores in topic_scores.items():
        avg = sum(scores) / len(scores)
        if avg < 60:
            interval_days = 1
            urgency = "High"
        elif avg < 80:
            interval_days = 3
            urgency = "Medium"
        else:
            interval_days = 7
            urgency = "Low"
        next_date = (today + dt.timedelta(days=interval_days)).isoformat()
        schedule.append(
            {
                "topic": topic,
                "average_score": round(avg, 1),
                "urgency": urgency,
                "next_review_date": next_date,
                "interval_days": interval_days,
            }
        )

    schedule.sort(key=lambda item: item["average_score"])
    return schedule


def build_learning_recommendations(quiz_history: list[dict[str, Any]]) -> dict[str, Any]:
    """Detect weak topics across quiz history and recommend adaptive difficulty + next steps."""
    if not quiz_history:
        return {
            "adaptive_difficulty": "medium",
            "average_score": 0,
            "weak_topics": [],
            "recommendations": [
                "Upload a PDF or pick a topic to take your first diagnostic quiz.",
                "Use the Pomodoro timer to log your first 25-minute focus session.",
            ],
        }

    recent = quiz_history[-10:]
    avg_score = round(sum(float(q.get("percentage", 0)) for q in recent) / len(recent), 1)
    if avg_score >= 85:
        adaptive_diff = "hard"
    elif avg_score >= 60:
        adaptive_diff = "medium"
    else:
        adaptive_diff = "easy"

    weak_agg: dict[str, list[float]] = {}
    for q in quiz_history:
        for wt in q.get("weak_topics", []):
            name = wt.get("topic")
            if name:
                weak_agg.setdefault(name, []).append(float(wt.get("accuracy", 50)))

    weak_list = [
        {"topic": t, "avg_accuracy": round(sum(vals) / len(vals), 1)}
        for t, vals in weak_agg.items()
    ]
    weak_list.sort(key=lambda x: x["avg_accuracy"])

    recs = [f"Recommended adaptive quiz difficulty: **{adaptive_diff.upper()}** (recent average: {avg_score}%)."]
    if weak_list:
        top_weak = ", ".join(w["topic"] for w in weak_list[:3])
        recs.append(f"Focus revision on weak topics: {top_weak}. Try the AI Tutor in step-by-step mode.")
    else:
        recs.append("Great consistency! Challenge yourself with Broad/Analytical questions in Timed Exam mode.")

    return {
        "adaptive_difficulty": adaptive_diff,
        "average_score": avg_score,
        "weak_topics": weak_list[:6],
        "recommendations": recs,
    }
