from __future__ import annotations

import uuid
from typing import Any

from flask import Blueprint, current_app, g, jsonify, request, session
from werkzeug.utils import secure_filename

from services.ai_service import reset_request_ai_overrides, set_request_ai_overrides

from services.pdf_service import (
    extract_pdf_document,
    extract_text_from_image_bytes,
    get_ocr_capabilities,
)
from services.study_engine import (
    analyze_past_papers,
    build_learning_recommendations,
    build_revision_schedule,
    evaluate_quiz_submission,
    generate_study_plan,
)

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _get_session_id() -> str:
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    return session["sid"]


def _get_api_key_override() -> str | None:
    # Header or session-scoped API key (v1 uses Flask session only, no DB)
    header_key = request.headers.get("X-OpenAI-Key", "").strip()
    if header_key:
        return header_key
    return (session.get("openai_api_key") or "").strip() or None


@api_bp.before_request
def _apply_session_ai_overrides() -> None:
    g._ai_override_token = set_request_ai_overrides(
        api_key=_get_api_key_override() or "",
        base_url=(session.get("ai_base_url") or ""),
        model=(session.get("ai_model") or ""),
        provider=(session.get("ai_provider") or ""),
    )


@api_bp.teardown_request
def _clear_session_ai_overrides(_exc: BaseException | None = None) -> None:
    token = getattr(g, "_ai_override_token", None)
    if token is not None:
        reset_request_ai_overrides(token)


def _services() -> tuple[Any, Any, Any]:
    store = current_app.extensions["session_store"]
    rag = current_app.extensions["rag_retriever"]
    ai = current_app.extensions["ai_service"]
    return store, rag, ai


@api_bp.route("/status", methods=["GET"])
def status():
    sid = _get_session_id()
    store, _, ai = _services()
    docs = store.get_documents(sid)
    has_key = bool(_get_api_key_override() or ai.has_api_key)
    ocr_caps = get_ocr_capabilities(current_app.config.get("TESSERACT_CMD", ""))
    return jsonify(
        {
            "status": "ok",
            "session_id": sid[:8],
            "ai_engine": ai._engine_label() if has_key else "builtin-nlp",
            "ai_provider": session.get("ai_provider", "builtin" if not has_key else ai._engine_label()),
            "ai_base_url": session.get("ai_base_url", current_app.config.get("OPENAI_BASE_URL", "")),
            "ai_model": session.get("ai_model", current_app.config.get("OPENAI_MODEL", "")),
            "has_api_key": has_key,
            "document_count": len(docs),
            "capabilities": ocr_caps,
            "storage_mode": "session+browser_localStorage (no database)",
        }
    )


@api_bp.route("/settings", methods=["POST"])
def update_settings():
    _get_session_id()
    data = request.get_json(silent=True) or {}
    if "openai_api_key" in data:
        key = (data.get("openai_api_key") or "").strip()
        if key:
            session["openai_api_key"] = key
        else:
            session.pop("openai_api_key", None)
    for field, sess_key in (
        ("provider", "ai_provider"),
        ("base_url", "ai_base_url"),
        ("model", "ai_model"),
    ):
        if field in data:
            val = (data.get(field) or "").strip()
            if val:
                session[sess_key] = val
            else:
                session.pop(sess_key, None)
    if "language" in data:
        session["language"] = data["language"]
    has_key = bool((session.get("openai_api_key") or "").strip() or current_app.config.get("OPENAI_API_KEY", "").strip())
    return jsonify({"ok": True, "has_api_key": has_key})


# ------------------------------------------------------------------
# Module 1: AI Document Intelligence
# ------------------------------------------------------------------
@api_bp.route("/docs", methods=["GET"])
def list_docs():
    sid = _get_session_id()
    store, _, _ = _services()
    docs = [d.to_summary_dict() for d in store.get_documents(sid)]
    return jsonify({"documents": docs})


@api_bp.route("/docs/upload", methods=["POST"])
def upload_docs():
    sid = _get_session_id()
    store, rag, _ = _services()
    files = request.files.getlist("files") or request.files.getlist("file")
    use_ocr = request.form.get("use_ocr", "false").lower() == "true"

    if not files:
        return jsonify({"error": "No PDF file provided."}), 400

    uploaded = []
    errors = []
    for f in files:
        filename = secure_filename(f.filename or "document.pdf")
        if not filename.lower().endswith(".pdf"):
            errors.append(f"{filename}: only PDF files are supported here.")
            continue
        raw_bytes = f.read()
        if not raw_bytes:
            errors.append(f"{filename}: file is empty.")
            continue
        try:
            doc = extract_pdf_document(
                file_bytes=raw_bytes,
                filename=filename,
                use_ocr=use_ocr,
                tesseract_cmd=current_app.config.get("TESSERACT_CMD", ""),
                chunk_size=current_app.config.get("CHUNK_SIZE", 900),
                chunk_overlap=current_app.config.get("CHUNK_OVERLAP", 150),
            )
            rag.index_document(doc)
            store.add_document(sid, doc)
            uploaded.append(doc.to_summary_dict())
        except Exception as exc:
            errors.append(f"{filename}: failed to extract text ({exc}).")

    if not uploaded and errors:
        return jsonify({"error": "; ".join(errors)}), 400

    return jsonify({"uploaded": uploaded, "errors": errors})


@api_bp.route("/docs/<doc_id>", methods=["DELETE"])
def delete_doc(doc_id: str):
    sid = _get_session_id()
    store, _, _ = _services()
    removed = store.remove_document(sid, doc_id)
    return jsonify({"removed": removed})


@api_bp.route("/docs/clear", methods=["POST"])
def clear_docs():
    sid = _get_session_id()
    store, _, _ = _services()
    store.clear_session(sid)
    return jsonify({"cleared": True})


@api_bp.route("/docs/ask", methods=["POST"])
def ask_docs():
    sid = _get_session_id()
    store, rag, ai = _services()
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    doc_ids = data.get("doc_ids") or None
    language = data.get("language", "english")

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    docs = store.get_documents(sid, doc_ids=doc_ids)
    if not docs:
        return jsonify({"error": "Upload at least one PDF first."}), 400

    chunks = rag.retrieve(question, docs, top_k=5)
    result = ai.answer_document_question(
        question=question,
        retrieved_chunks=chunks,
        language=language,
        api_key_override=_get_api_key_override(),
    )
    return jsonify(result)


@api_bp.route("/docs/summarize", methods=["POST"])
def summarize_doc():
    sid = _get_session_id()
    store, _, ai = _services()
    data = request.get_json(silent=True) or {}
    doc_id = data.get("doc_id")
    language = data.get("language", "english")

    docs = store.get_documents(sid, doc_ids=[doc_id] if doc_id else None)
    if not docs:
        return jsonify({"error": "No matching PDF found in session."}), 400

    result = ai.summarize_document(
        docs[0],
        language=language,
        api_key_override=_get_api_key_override(),
    )
    result["filename"] = docs[0].filename
    return jsonify(result)


@api_bp.route("/docs/compare", methods=["POST"])
def compare_docs():
    sid = _get_session_id()
    store, _, ai = _services()
    data = request.get_json(silent=True) or {}
    doc_ids = data.get("doc_ids") or None
    language = data.get("language", "english")

    docs = store.get_documents(sid, doc_ids=doc_ids)
    if len(docs) < 2:
        return jsonify({"error": "Upload or select at least 2 PDFs to compare."}), 400

    result = ai.compare_documents(
        docs,
        language=language,
        api_key_override=_get_api_key_override(),
    )
    return jsonify(result)


# ------------------------------------------------------------------
# Module 2: AI Personal Tutor
# ------------------------------------------------------------------
@api_bp.route("/tutor/explain", methods=["POST"])
def tutor_explain():
    sid = _get_session_id()
    store, rag, ai = _services()
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    subject = data.get("subject", "General")
    mode = data.get("mode", "explain")
    language = data.get("language", "english")
    use_docs = bool(data.get("use_docs", False))

    if not query:
        return jsonify({"error": "Please enter a topic or question."}), 400

    context_chunks = []
    if use_docs:
        docs = store.get_documents(sid)
        if docs:
            context_chunks = rag.retrieve(query, docs, top_k=3)

    result = ai.tutor_respond(
        query=query,
        subject=subject,
        mode=mode,
        language=language,
        context_chunks=context_chunks,
        api_key_override=_get_api_key_override(),
    )
    return jsonify(result)


# ------------------------------------------------------------------
# Module 3: Smart Exam Preparation
# ------------------------------------------------------------------
@api_bp.route("/exam/generate", methods=["POST"])
def exam_generate():
    sid = _get_session_id()
    store, _, ai = _services()
    data = request.get_json(silent=True) or {}
    topic = (data.get("topic") or "").strip()
    subject = (data.get("subject") or topic or "General").strip()
    doc_ids = data.get("doc_ids") or None
    question_type = data.get("question_type", "mixed")
    difficulty = data.get("difficulty", "medium")
    count = int(data.get("count", 5))
    language = data.get("language", "english")

    docs = store.get_documents(sid, doc_ids=doc_ids) if doc_ids is not None else store.get_documents(sid)
    if not docs and not topic:
        return jsonify({"error": "Provide a topic or upload a PDF to generate a quiz."}), 400

    generated = ai.generate_quiz(
        topic=topic,
        docs=docs,
        question_type=question_type,
        difficulty=difficulty,
        count=count,
        language=language,
        api_key_override=_get_api_key_override(),
    )
    quiz_id = f"quiz_{uuid.uuid4().hex[:10]}"
    quiz_record = {
        "quiz_id": quiz_id,
        "subject": subject,
        "difficulty": difficulty,
        "questions": generated["questions"],
        "engine": generated["engine"],
    }
    store.save_quiz(sid, quiz_record)

    # Return public view (hide answers until submission)
    public_questions = [
        {
            "id": q["id"],
            "type": q["type"],
            "topic": q.get("topic", subject),
            "difficulty": q.get("difficulty", difficulty),
            "question": q["question"],
            "options": q.get("options", []),
            "source_ref": q.get("source_ref", ""),
        }
        for q in generated["questions"]
    ]
    return jsonify(
        {
            "quiz_id": quiz_id,
            "subject": subject,
            "difficulty": difficulty,
            "engine": generated["engine"],
            "questions": public_questions,
        }
    )


@api_bp.route("/exam/evaluate", methods=["POST"])
def exam_evaluate():
    sid = _get_session_id()
    store, _, _ = _services()
    data = request.get_json(silent=True) or {}
    quiz_id = data.get("quiz_id")
    answers = data.get("answers") or {}

    quiz = store.get_quiz(sid, quiz_id) if quiz_id else None
    if not quiz:
        return jsonify({"error": "Quiz session not found. Please generate a new quiz."}), 404

    evaluation = evaluate_quiz_submission(quiz, answers)
    return jsonify(evaluation)


@api_bp.route("/exam/analyze-papers", methods=["POST"])
def analyze_papers():
    sid = _get_session_id()
    store, _, _ = _services()

    texts: list[str] = []
    if request.is_json:
        data = request.get_json(silent=True) or {}
        if data.get("text"):
            texts.append(data["text"])
        doc_ids = data.get("doc_ids") or []
        if doc_ids:
            for d in store.get_documents(sid, doc_ids=doc_ids):
                texts.append(d.full_text)
    else:
        raw_text = request.form.get("text", "")
        if raw_text.strip():
            texts.append(raw_text)
        for f in request.files.getlist("files"):
            if f.filename and f.filename.lower().endswith(".pdf"):
                doc = extract_pdf_document(f.read(), secure_filename(f.filename))
                texts.append(doc.full_text)

    analysis = analyze_past_papers(texts)
    return jsonify(analysis)


# ------------------------------------------------------------------
# Module 4: Personalized Learning
# ------------------------------------------------------------------
@api_bp.route("/planner/generate", methods=["POST"])
def planner_generate():
    data = request.get_json(silent=True) or {}
    subjects = data.get("subjects") or []
    if isinstance(subjects, str):
        subjects = [s.strip() for s in subjects.split(",") if s.strip()]
    exam_date = data.get("exam_date", "")
    daily_hours = data.get("daily_hours", 3)
    weak_topics = data.get("weak_topics") or []
    return jsonify(
        generate_study_plan(
            subjects=subjects,
            exam_date=exam_date,
            daily_hours=daily_hours,
            weak_topics=weak_topics,
        )
    )


@api_bp.route("/planner/revision", methods=["POST"])
def planner_revision():
    data = request.get_json(silent=True) or {}
    quiz_history = data.get("quiz_history") or []
    return jsonify({"revision_schedule": build_revision_schedule(quiz_history)})


@api_bp.route("/learning/recommendations", methods=["POST"])
def learning_recommendations():
    data = request.get_json(silent=True) or {}
    quiz_history = data.get("quiz_history") or []
    return jsonify(build_learning_recommendations(quiz_history))


# ------------------------------------------------------------------
# Module 5: Smart Learning Tools
# ------------------------------------------------------------------
@api_bp.route("/tools/generate", methods=["POST"])
def tools_generate():
    sid = _get_session_id()
    store, _, ai = _services()
    data = request.get_json(silent=True) or {}
    tool_type = data.get("tool_type", "notes")
    topic = (data.get("topic") or "").strip()
    doc_ids = data.get("doc_ids")
    language = data.get("language", "english")

    docs = store.get_documents(sid, doc_ids=doc_ids) if doc_ids else store.get_documents(sid)
    if not docs and not topic:
        return jsonify({"error": "Enter a topic or upload a PDF first."}), 400

    result = ai.generate_learning_tool(
        tool_type=tool_type,
        topic=topic,
        docs=docs,
        language=language,
        api_key_override=_get_api_key_override(),
    )
    return jsonify(result)


@api_bp.route("/tools/transcribe", methods=["POST"])
def tools_transcribe():
    _, _, ai = _services()
    f = request.files.get("audio")
    if not f:
        return jsonify({"error": "No audio file uploaded."}), 400
    result = ai.transcribe_audio_bytes(
        audio_bytes=f.read(),
        filename=secure_filename(f.filename or "lecture.mp3"),
        api_key_override=_get_api_key_override(),
    )
    return jsonify(result)


@api_bp.route("/tools/format-transcript", methods=["POST"])
def format_transcript():
    _, _, ai = _services()
    data = request.get_json(silent=True) or {}
    transcript = (data.get("transcript") or "").strip()
    language = data.get("language", "english")
    if not transcript:
        return jsonify({"error": "Transcript text is empty."}), 400
    return jsonify(
        ai.format_transcript_to_notes(
            transcript=transcript,
            language=language,
            api_key_override=_get_api_key_override(),
        )
    )


@api_bp.route("/tools/handwriting", methods=["POST"])
def tools_handwriting():
    _, _, ai = _services()
    f = request.files.get("image")
    if not f:
        return jsonify({"error": "No image file uploaded."}), 400
    raw = f.read()
    mime = f.mimetype or "image/png"
    tesseract_text, _ = extract_text_from_image_bytes(
        raw, tesseract_cmd=current_app.config.get("TESSERACT_CMD", "")
    )
    result = ai.recognize_handwriting(
        image_bytes=raw,
        mime_type=mime,
        tesseract_text=tesseract_text,
        api_key_override=_get_api_key_override(),
    )
    return jsonify(result)
