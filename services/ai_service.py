from __future__ import annotations

import base64
import contextvars
import json
import logging
import math
import re
from collections import Counter
from typing import Any

from openai import OpenAI

from services.rag_service import tokenize
from services.session_store import DocumentRecord

_request_ai_overrides: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "request_ai_overrides", default=None
)


def set_request_ai_overrides(
    api_key: str = "",
    base_url: str = "",
    model: str = "",
    provider: str = "",
) -> contextvars.Token[dict[str, str] | None]:
    """Attach per-request AI provider overrides (from Flask session) safely."""
    return _request_ai_overrides.set(
        {
            "api_key": api_key.strip(),
            "base_url": base_url.strip(),
            "model": model.strip(),
            "provider": provider.strip(),
        }
    )


def reset_request_ai_overrides(token: contextvars.Token[dict[str, str] | None]) -> None:
    _request_ai_overrides.reset(token)


def _parse_json_payload(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


class AIService:
    """
    Unified AI & NLP service.
    Uses an OpenAI-compatible API when an API key is configured, and falls back
    gracefully to built-in extractive/structural NLP engines so all 6 modules
    remain functional out-of-the-box during local development and demos.
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        whisper_model: str = "whisper-1",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.embedding_model = embedding_model
        self.whisper_model = whisper_model

    @property
    def has_api_key(self) -> bool:
        return bool(self._resolve_key())

    def _overrides(self) -> dict[str, str]:
        return _request_ai_overrides.get() or {}

    def _resolve_key(self, api_key_override: str | None = None) -> str:
        ov = self._overrides()
        return (api_key_override or ov.get("api_key") or self.api_key or "").strip()

    def _resolve_base_url(self) -> str:
        ov = self._overrides()
        return (ov.get("base_url") or self.base_url or "https://api.openai.com/v1").strip()

    def _resolve_model(self) -> str:
        ov = self._overrides()
        return (ov.get("model") or self.model or "gpt-4o-mini").strip()

    def _engine_label(self) -> str:
        ov = self._overrides()
        if ov.get("provider"):
            return ov["provider"]
        base = self._resolve_base_url().lower()
        if "generativelanguage.googleapis.com" in base:
            return "gemini"
        if "groq.com" in base:
            return "groq"
        if "openrouter.ai" in base:
            return "openrouter"
        if "localhost" in base or "127.0.0.1" in base:
            return "local-llm"
        return "openai"

    def _client(self, api_key_override: str | None = None) -> OpenAI:
        key = self._resolve_key(api_key_override)
        base_url = self._resolve_base_url()
        return OpenAI(api_key=key, base_url=base_url or None)

    def embed_texts(
        self, texts: list[str], api_key_override: str | None = None
    ) -> list[list[float]] | None:
        key = self._resolve_key(api_key_override)
        if not key or not texts:
            return None
        # Only attempt OpenAI embeddings when using OpenAI endpoint
        if "api.openai.com" not in self._resolve_base_url().lower():
            return None
        try:
            client = self._client(key)
            resp = client.embeddings.create(
                model=self.embedding_model,
                input=[t[:6000] for t in texts],
            )
            return [item.embedding for item in resp.data]
        except Exception:
            return None

    def _chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key_override: str | None = None,
        temperature: float = 0.3,
        json_mode: bool = False,
    ) -> str | None:
        key = self._resolve_key(api_key_override)
        if not key:
            return None
        client = self._client(key)
        model_name = self._resolve_model()
        base_kwargs: dict[str, Any] = {
            "model": model_name,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            kwargs = dict(base_kwargs)
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content
        except Exception as exc:
            if json_mode:
                try:
                    resp = client.chat.completions.create(**base_kwargs)
                    return resp.choices[0].message.content
                except Exception as retry_exc:
                    logging.getLogger(__name__).warning(
                        "LLM API call failed (%s): %s", model_name, retry_exc
                    )
                    return None
            logging.getLogger(__name__).warning(
                "LLM API call failed (%s): %s", model_name, exc
            )
            return None

    # ------------------------------------------------------------------
    # Module 1: AI Document Intelligence
    # ------------------------------------------------------------------
    def answer_document_question(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        language: str = "english",
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        if not retrieved_chunks:
            return {
                "answer": "No document content is available yet. Please upload at least one PDF first.",
                "citations": [],
                "engine": "system",
            }

        context_lines = []
        for idx, ch in enumerate(retrieved_chunks, start=1):
            context_lines.append(
                f"[{idx}] Source: {ch['filename']} | Page {ch['page_num']}\n{ch['text']}"
            )
        context_block = "\n\n".join(context_lines)

        lang_instruction = _language_instruction(language)
        system_prompt = (
            "You are an academic AI Document Intelligence assistant. "
            "Answer the student's question strictly using the provided PDF excerpts. "
            "Cite sources inline as [Source: filename, Page X]. "
            f"{lang_instruction}"
        )
        user_prompt = f"Question: {question}\n\nRetrieved PDF Excerpts:\n{context_block}"

        llm_reply = self._chat_completion(
            system_prompt, user_prompt, api_key_override=api_key_override
        )
        citations = [
            {
                "filename": ch["filename"],
                "page_num": ch["page_num"],
                "score": ch["score"],
                "snippet": ch["text"][:220] + ("..." if len(ch["text"]) > 220 else ""),
            }
            for ch in retrieved_chunks
        ]

        if llm_reply:
            return {"answer": llm_reply, "citations": citations, "engine": self._engine_label()}

        # Built-in extractive RAG answer synthesis
        top_sentences = _extract_relevant_sentences(question, retrieved_chunks, limit=5)
        if not top_sentences:
            top_sentences = [
                (retrieved_chunks[0]["text"][:320], retrieved_chunks[0]["filename"], retrieved_chunks[0]["page_num"])
            ]

        bullet_lines = [
            f"- {sent} *(Source: {fname}, Page {pnum})*"
            for sent, fname, pnum in top_sentences
        ]
        prefix = ""
        if language == "bilingual":
            prefix = (
                "**উত্তর (Bangla–English Summary):** আপলোড করা PDF থেকে প্রাপ্ত প্রাসঙ্গিক তথ্য নিচে দেওয়া হলো:\n\n"
            )
        elif language == "bangla":
            prefix = "**নথি থেকে প্রাপ্ত উত্তর (Document Excerpt Answer):**\n\n"
        else:
            prefix = "**Answer from uploaded PDF(s):**\n\n"

        answer = prefix + "\n".join(bullet_lines)
        return {"answer": answer, "citations": citations, "engine": "builtin-nlp"}

    def summarize_document(
        self,
        doc: DocumentRecord,
        language: str = "english",
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        sample_text = doc.full_text[:14000]
        lang_instruction = _language_instruction(language)
        system_prompt = (
            "Summarize the academic document clearly. Provide: "
            "(1) Executive Summary, (2) 5-8 Key Points with page references if visible, "
            "and (3) Important Terms/Concepts. "
            f"{lang_instruction}"
        )
        llm_reply = self._chat_completion(
            system_prompt,
            f"Document: {doc.filename}\n\n{sample_text}",
            api_key_override=api_key_override,
        )
        if llm_reply:
            return {"summary": llm_reply, "engine": self._engine_label()}

        key_sentences = _extractive_summary(doc.pages, max_sentences=7)
        keywords = _top_keywords(doc.full_text, top_n=10)

        lines = [f"### Summary of `{doc.filename}` ({doc.page_count} pages)"]
        if language in ("bangla", "bilingual"):
            lines.append("\n**সারসংক্ষেপ ও মূল পয়েন্ট (Key Points):**")
        else:
            lines.append("\n**Key Takeaways:**")
        for sent, pnum in key_sentences:
            lines.append(f"- {sent} *(Page {pnum})*")
        lines.append("\n**Core Concepts / Keywords:** " + ", ".join(f"`{k}`" for k in keywords))
        return {"summary": "\n".join(lines), "engine": "builtin-nlp"}

    def compare_documents(
        self,
        docs: list[DocumentRecord],
        language: str = "english",
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        if len(docs) < 2:
            return {
                "comparison": "Please select at least 2 uploaded PDFs to compare.",
                "shared_topics": [],
                "doc_profiles": [],
                "engine": "system",
            }

        excerpts = "\n\n---\n\n".join(
            f"Document {i + 1}: {d.filename} ({d.page_count} pages)\n{d.full_text[:5500]}"
            for i, d in enumerate(docs)
        )
        lang_instruction = _language_instruction(language)
        llm_reply = self._chat_completion(
            f"Compare these academic documents: shared topics, key differences, depth/focus, and how a student should study them together. {lang_instruction}",
            excerpts,
            api_key_override=api_key_override,
        )

        # Compute quantitative NLP comparison alongside AI analysis
        doc_kw_sets: list[tuple[DocumentRecord, list[str]]] = [
            (d, _top_keywords(d.full_text, top_n=18)) for d in docs
        ]
        shared = set(doc_kw_sets[0][1])
        for _, kws in doc_kw_sets[1:]:
            shared &= set(kws)

        profiles = []
        for d, kws in doc_kw_sets:
            unique = [k for k in kws if k not in shared][:8]
            profiles.append(
                {
                    "doc_id": d.doc_id,
                    "filename": d.filename,
                    "page_count": d.page_count,
                    "word_count": sum(len(p["text"].split()) for p in d.pages),
                    "top_topics": kws[:8],
                    "unique_topics": unique,
                }
            )

        if llm_reply:
            return {
                "comparison": llm_reply,
                "shared_topics": sorted(shared),
                "doc_profiles": profiles,
                "engine": self._engine_label(),
            }

        lines = ["### Multi-Document Comparison"]
        if shared:
            lines.append(
                "\n**Shared Core Topics:** " + ", ".join(f"`{t}`" for t in sorted(shared))
            )
        else:
            lines.append(
                "\n**Shared Core Topics:** Minimal direct keyword overlap — these documents cover complementary subjects."
            )
        lines.append("\n**Document Breakdown:**")
        for prof in profiles:
            lines.append(
                f"- **{prof['filename']}** ({prof['page_count']} pages, {prof['word_count']} words) — "
                f"Unique focus: {', '.join(prof['unique_topics'][:5]) or 'General overview'}"
            )
        return {
            "comparison": "\n".join(lines),
            "shared_topics": sorted(shared),
            "doc_profiles": profiles,
            "engine": "builtin-nlp",
        }

    # ------------------------------------------------------------------
    # Module 2: AI Personal Tutor
    # ------------------------------------------------------------------
    def tutor_respond(
        self,
        query: str,
        subject: str = "General",
        mode: str = "explain",
        language: str = "english",
        context_chunks: list[dict[str, Any]] | None = None,
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        context_note = ""
        if context_chunks:
            context_note = "\n\nReference Material from student's PDFs:\n" + "\n".join(
                f"[{c['filename']} p.{c['page_num']}] {c['text'][:400]}"
                for c in context_chunks[:3]
            )

        lang_instruction = _language_instruction(language)
        system_prompt = (
            "You are an encouraging, structured AI Personal Tutor for students. "
            f"Subject: {subject}. Mode: {mode}. {lang_instruction} "
            "Return valid JSON with keys: "
            '"title" (string), '
            '"explanation" (markdown string with clear sections & examples), '
            '"steps" (array of step-by-step strings), '
            '"hints" (array of progressive hints for guided solving), '
            '"practice_question" (string).'
        )
        user_prompt = f"Student Request ({mode}): {query}{context_note}"

        raw = self._chat_completion(
            system_prompt,
            user_prompt,
            api_key_override=api_key_override,
            json_mode=True,
        )
        if raw:
            parsed = _parse_json_payload(raw)
            if parsed:
                parsed["engine"] = self._engine_label()
                parsed["language"] = language
                parsed["mode"] = mode
                return parsed

        return _builtin_tutor_response(
            query=query,
            subject=subject,
            mode=mode,
            language=language,
            context_chunks=context_chunks or [],
        )

    # ------------------------------------------------------------------
    # Module 3: Smart Exam Preparation (Quiz Generation)
    # ------------------------------------------------------------------
    def generate_quiz(
        self,
        topic: str,
        docs: list[DocumentRecord],
        question_type: str = "mixed",
        difficulty: str = "medium",
        count: int = 5,
        language: str = "english",
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        count = max(1, min(int(count), 15))
        source_context = ""
        if docs:
            joined = "\n\n".join(
                f"[{d.filename} p.{p['page_num']}] {p['text'][:700]}"
                for d in docs
                for p in d.pages[:5]
            )
            source_context = joined[:10000]

        lang_instruction = _language_instruction(language)
        system_prompt = (
            "You are an academic exam generator. Create high-quality exam questions. "
            f"{lang_instruction} "
            "Return valid JSON with key 'questions' containing an array of objects. Each object must have: "
            "'id' (string), 'type' ('mcq' | 'short' | 'broad'), 'topic' (string), "
            "'difficulty' ('easy' | 'medium' | 'hard'), 'question' (string), "
            "'options' (array of 4 strings for mcq, else []), "
            "'correct_answer' (string; exact option text for mcq or concise model answer), "
            "'keywords' (array of 3-5 key grading concepts), "
            "'explanation' (string explaining why the answer is correct), "
            "'source_ref' (string like 'filename.pdf, Page 2' or 'Topic Knowledge')."
        )
        user_prompt = (
            f"Topic/Focus: {topic or 'Uploaded Study Materials'}\n"
            f"Question Type: {question_type}\n"
            f"Difficulty: {difficulty}\n"
            f"Number of Questions: {count}\n"
            f"Source Content:\n{source_context or 'No PDF attached; use standard curriculum knowledge for this topic.'}"
        )

        raw = self._chat_completion(
            system_prompt,
            user_prompt,
            api_key_override=api_key_override,
            json_mode=True,
        )
        if raw:
            data = _parse_json_payload(raw)
            if data:
                questions = data.get("questions", [])
                if questions:
                    return {"questions": questions[:count], "engine": self._engine_label()}

        return {
            "questions": _builtin_generate_quiz(
                topic=topic,
                docs=docs,
                question_type=question_type,
                difficulty=difficulty,
                count=count,
                language=language,
            ),
            "engine": "builtin-nlp",
        }

    # ------------------------------------------------------------------
    # Module 5: Smart Learning Tools
    # ------------------------------------------------------------------
    def generate_learning_tool(
        self,
        tool_type: str,
        topic: str,
        docs: list[DocumentRecord],
        language: str = "english",
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        source_text = "\n\n".join(
            f"[{d.filename} p.{p['page_num']}] {p['text'][:700]}"
            for d in docs
            for p in d.pages[:5]
        )[:9000]

        lang_instruction = _language_instruction(language)

        if tool_type == "flashcards":
            system_prompt = (
                f"Generate 6-10 study flashcards as JSON: "
                f'{{"flashcards": [{{"front": "...", "back": "...", "tag": "..."}}]}}. {lang_instruction}'
            )
            raw = self._chat_completion(
                system_prompt,
                f"Topic: {topic}\nContext:\n{source_text}",
                api_key_override=api_key_override,
                json_mode=True,
            )
            if raw:
                data = _parse_json_payload(raw)
                if data and data.get("flashcards"):
                    return {"tool_type": tool_type, "flashcards": data["flashcards"], "engine": self._engine_label()}
            return {
                "tool_type": tool_type,
                "flashcards": _builtin_flashcards(topic, docs, language),
                "engine": "builtin-nlp",
            }

        if tool_type == "mindmap":
            system_prompt = (
                "Generate a Mermaid.js flowchart (`flowchart TD`) representing the topic hierarchy and relationships. "
                "Keep node labels short without special quotes/brackets inside labels. "
                "Return JSON: {\"mermaid\": \"flowchart TD\\n ...\", \"summary\": \"...\"}."
            )
            raw = self._chat_completion(
                system_prompt,
                f"Topic: {topic}\nContext:\n{source_text}",
                api_key_override=api_key_override,
                json_mode=True,
            )
            if raw:
                data = _parse_json_payload(raw)
                if data and data.get("mermaid"):
                    return {
                        "tool_type": tool_type,
                        "mermaid": data["mermaid"],
                        "content": data.get("summary", ""),
                        "engine": self._engine_label(),
                    }
            mermaid_code, summary = _builtin_mindmap(topic, docs)
            return {
                "tool_type": tool_type,
                "mermaid": mermaid_code,
                "content": summary,
                "engine": "builtin-nlp",
            }

        prompts_by_tool = {
            "notes": "Create clean, structured study notes with definitions, formulas/rules, examples, and quick-review bullet points.",
            "assignment": "Create a comprehensive academic assignment outline: Title, Objectives/Thesis, Section-by-Section Structure, Key Arguments/Evidence, and Conclusion & Reference Checklist.",
            "presentation": "Create a 7-slide academic presentation plan: Slide Title, 3-4 concise bullet points per slide, visual/diagram suggestion, and speaker notes.",
        }
        task_prompt = prompts_by_tool.get(tool_type, prompts_by_tool["notes"])
        llm_reply = self._chat_completion(
            f"{task_prompt} {lang_instruction}",
            f"Topic: {topic or 'Uploaded PDFs'}\nContext:\n{source_text}",
            api_key_override=api_key_override,
        )
        if llm_reply:
            return {"tool_type": tool_type, "content": llm_reply, "engine": self._engine_label()}

        return {
            "tool_type": tool_type,
            "content": _builtin_structured_tool(tool_type, topic, docs, language),
            "engine": "builtin-nlp",
        }

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        filename: str,
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        key = self._resolve_key(api_key_override)
        if not key:
            return {
                "transcript": "",
                "notes": "",
                "engine": "unavailable",
                "message": (
                    "Server-side audio file transcription requires an OpenAI API key (Whisper). "
                    "You can still use the Live Browser Speech-to-Text recorder right here with zero API key!"
                ),
            }
        try:
            import io

            client = self._client(key)
            buf = io.BytesIO(audio_bytes)
            buf.name = filename or "lecture.mp3"
            transcript_obj = client.audio.transcriptions.create(
                model=self.whisper_model,
                file=buf,
            )
            transcript_text = getattr(transcript_obj, "text", str(transcript_obj))
            notes_resp = self.format_transcript_to_notes(
                transcript_text, api_key_override=key
            )
            return {
                "transcript": transcript_text,
                "notes": notes_resp["notes"],
                "engine": "openai-whisper",
            }
        except Exception as exc:
            return {
                "transcript": "",
                "notes": "",
                "engine": "error",
                "message": f"Audio transcription failed: {exc}",
            }

    def format_transcript_to_notes(
        self,
        transcript: str,
        language: str = "english",
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        lang_instruction = _language_instruction(language)
        llm_reply = self._chat_completion(
            f"Turn this lecture transcript into clean structured study notes with Headings, Key Concepts, and Action Items. {lang_instruction}",
            transcript[:12000],
            api_key_override=api_key_override,
        )
        if llm_reply:
            return {"notes": llm_reply, "engine": self._engine_label()}

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript.strip()) if s.strip()]
        keywords = _top_keywords(transcript, top_n=8)
        notes = [
            "### Structured Lecture Notes",
            "\n**Key Topics Detected:** " + (", ".join(f"`{k}`" for k in keywords) or "General lecture"),
            "\n**Main Points:**",
        ]
        for s in sentences[:12]:
            notes.append(f"- {s}")
        return {"notes": "\n".join(notes), "engine": "builtin-nlp"}

    def recognize_handwriting(
        self,
        image_bytes: bytes,
        mime_type: str,
        tesseract_text: str = "",
        api_key_override: str | None = None,
    ) -> dict[str, Any]:
        key = self._resolve_key(api_key_override)
        if key:
            try:
                client = self._client(key)
                b64 = base64.b64encode(image_bytes).decode("utf-8")
                resp = client.chat.completions.create(
                    model=self._resolve_model(),
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Transcribe any handwritten or printed study notes in this image accurately, then organize them into clean markdown study notes.",
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                                },
                            ],
                        }
                    ],
                )
                return {
                    "text": resp.choices[0].message.content,
                    "engine": "openai-vision",
                }
            except Exception:
                pass

        if tesseract_text:
            formatted = self.format_transcript_to_notes(tesseract_text)
            return {
                "text": f"### Extracted OCR Text\n\n{tesseract_text}\n\n{formatted['notes']}",
                "engine": "tesseract-ocr",
            }

        return {
            "text": (
                "Handwritten note recognition works via OpenAI Vision (when an API key is configured) "
                "or local Tesseract OCR (when Tesseract + Pillow are installed). Neither is currently configured."
            ),
            "engine": "unavailable",
        }


# ----------------------------------------------------------------------
# Built-in NLP Helpers (zero-key fallback implementations)
# ----------------------------------------------------------------------
def _language_instruction(language: str) -> str:
    if language == "bangla":
        return "Respond primarily in clear, academic Bengali (বাংলা), keeping technical terms in English parentheses where helpful."
    if language == "bilingual":
        return (
            "Use Bangla-English bilingual mode: explain concepts clearly in both English and Bengali (বাংলা) "
            "side by side so Bengali-speaking students understand both the intuition and English exam terminology."
        )
    return "Respond in clear, structured academic English."


def _top_keywords(text: str, top_n: int = 10) -> list[str]:
    counts = Counter(tokenize(text))
    return [word for word, _ in counts.most_common(top_n)]


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip() for s in raw if len(s.strip()) >= 25]


def _extract_relevant_sentences(
    query: str, chunks: list[dict[str, Any]], limit: int = 5
) -> list[tuple[str, str, int]]:
    q_tokens = set(tokenize(query))
    candidates: list[tuple[float, str, str, int]] = []
    seen = set()

    for ch in chunks:
        for sent in _split_sentences(ch["text"]):
            key = sent.lower()[:80]
            if key in seen:
                continue
            seen.add(key)
            s_tokens = set(tokenize(sent))
            overlap = len(q_tokens & s_tokens)
            score = overlap + (ch["score"] * 2.0)
            candidates.append((score, sent, ch["filename"], ch["page_num"]))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(sent, fn, pg) for _, sent, fn, pg in candidates[:limit]]


def _extractive_summary(
    pages: list[dict[str, Any]], max_sentences: int = 7
) -> list[tuple[str, int]]:
    all_text = " ".join(p.get("text", "") for p in pages)
    freq = Counter(tokenize(all_text))
    if not freq:
        return []
    max_f = max(freq.values())
    norm_freq = {w: c / max_f for w, c in freq.items()}

    scored: list[tuple[float, int, str]] = []
    seen = set()
    for page in pages:
        pnum = page.get("page_num", 1)
        for sent in _split_sentences(page.get("text", "")):
            if len(sent) > 320:
                continue
            key = sent.lower()[:70]
            if key in seen:
                continue
            seen.add(key)
            tokens = tokenize(sent)
            if not tokens:
                continue
            score = sum(norm_freq.get(t, 0.0) for t in tokens) / math.sqrt(len(tokens))
            scored.append((score, pnum, sent))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:max_sentences]
    # Re-sort chronologically by page number
    top.sort(key=lambda x: x[1])
    return [(sent, pnum) for _, pnum, sent in top]


def _try_solve_math_expression(query: str) -> list[str] | None:
    """Provide guided math calculation steps for basic arithmetic/algebraic queries."""
    cleaned = query.strip()
    # Check for simple arithmetic equation or expression like "solve 2x + 4 = 10" or "calculate (12 * 5) + 8"
    lin_match = re.search(r"(-?\d*\.?\d*)\s*x\s*([+-]\s*\d+\.?\d*)?\s*=\s*(-?\d+\.?\d*)", cleaned.replace(" ", ""))
    if lin_match:
        a_str, b_str, c_str = lin_match.groups()
        a = -1.0 if a_str == "-" else (1.0 if a_str in ("", "+") else float(a_str))
        b = float(b_str) if b_str else 0.0
        c = float(c_str)
        if a != 0:
            rhs = c - b
            x_val = rhs / a
            return [
                f"Identify the linear equation: {a:g}x + ({b:g}) = {c:g}.",
                f"Isolate the x-term by subtracting {b:g} from both sides: {a:g}x = {rhs:g}.",
                f"Divide both sides by {a:g}: x = {rhs:g} / {a:g} = {x_val:g}.",
                f"Verify by substituting x = {x_val:g} back into the original equation.",
            ]

    expr_match = re.search(r"([\d\.\+\-\*\/\(\)\s]{3,})", cleaned)
    if expr_match and any(op in expr_match.group(1) for op in "+-*/"):
        expr = expr_match.group(1).strip()
        if re.fullmatch(r"[\d\.\+\-\*\/\(\)\s]+", expr):
            try:
                val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - strictly validated chars
                return [
                    f"Write down the expression clearly: `{expr}`.",
                    "Apply order of operations (PEMDAS/BODMAS): parentheses first, then multiplication/division, then addition/subtraction.",
                    f"Final evaluated result: **{val}**.",
                ]
            except Exception:
                pass
    return None


def _builtin_tutor_response(
    query: str,
    subject: str,
    mode: str,
    language: str,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    math_steps = _try_solve_math_expression(query)
    context_snippet = ""
    if context_chunks:
        top = context_chunks[0]
        context_snippet = f"\n\n**From your uploaded PDF (`{top['filename']}`, Page {top['page_num']}):**\n> {top['text'][:350]}..."

    if math_steps:
        steps = math_steps
    else:
        steps = [
            f"**Step 1 — Core Definition:** Break `{query}` into its fundamental concept within **{subject}**.",
            "**Step 2 — Underlying Principle:** Identify the rule, formula, or cause-and-effect mechanism behind it.",
            "**Step 3 — Concrete Example:** Apply the concept to a simple, real-world or textbook case before tackling edge cases.",
            "**Step 4 — Self-Check:** Summarize the idea in one sentence in your own words.",
        ]

    if language == "bilingual":
        title = f"Bangla–English Tutor Guide: {query[:60]}"
        explanation = (
            f"### {subject} Explanation (Bangla–English Mode)\n\n"
            f"**English Overview:** Let's break down **{query}** systematically. Start by identifying the core terms, "
            f"connecting them to known principles in {subject}, and testing understanding with a concrete example.\n\n"
            f"**বাংলা ব্যাখ্যা (Bangla Explanation):** **{query}** বিষয়টি সহজে বুঝতে হলে প্রথমে এর মূল ধারণা (core concept) "
            f"এবং সংজ্ঞা পরিষ্কারভাবে জানতে হবে। ধাপে ধাপে নিচের উদাহরণ ও হিন্টগুলো অনুসরণ করলে {subject}-এর এই টপিকটি দ্রুত আয়ত্ত করা যাবে।"
            f"{context_snippet}"
        )
        hints = [
            "হিন্ট ১ (Hint 1): প্রশ্ন বা টপিকটির মূল কীওয়ার্ডগুলো আলাদা করে দেখো (Identify the key variables or terms).",
            "হিন্ট ২ (Hint 2): এই টপিকের সাথে কোন মূল সূত্র বা নিয়মটি জড়িত তা মনে করো (Recall the governing rule/formula).",
            "হিন্ট ৩ (Hint 3): ছোট একটি উদাহরণ দিয়ে যাচাই করে উত্তরটি ধাপে ধাপে লেখো (Test with a simple case first).",
        ]
        practice_q = f"নিজের ভাষায় (বাংলা বা ইংরেজিতে) ব্যাখ্যা করো: '{query}'-এর মূল নীতি ও একটি বাস্তব উদাহরণ দাও।"
    elif language == "bangla":
        title = f"টিউটর গাইড: {query[:60]}"
        explanation = (
            f"### {subject} — ধাপে ধাপে ব্যাখ্যা\n\n"
            f"**বিষয়:** {query}\n\n"
            f"যেকোনো জটিল টপিক সহজে শেখার জন্য প্রথমে মূল সংজ্ঞা, এরপর প্রাসঙ্গিক নিয়ম/সূত্র এবং সবশেষে একটি বাস্তব উদাহরণ দেখা উচিত।"
            f"{context_snippet}"
        )
        hints = [
            "হিন্ট ১: মূল ধারণা এবং প্রদত্ত তথ্যগুলো আলাদা করে চিহ্নিত করো।",
            "হিন্ট ২: কোন নিয়ম বা সূত্র এখানে প্রযোজ্য তা যাচাই করো।",
            "হিন্ট ৩: ধাপে ধাপে সমাধান করে শেষ ফলাফল মিলিয়ে দেখো।",
        ]
        practice_q = f"অনুশীলন প্রশ্ন: '{query}' সম্পর্কিত একটি সংক্ষিপ্ত উদাহরণসহ ব্যাখ্যা লেখো।"
    else:
        title = f"{subject} Tutor Guide: {query[:60]}"
        explanation = (
            f"### {subject} — {mode.title()} Walkthrough\n\n"
            f"**Topic:** {query}\n\n"
            f"To master this topic efficiently, anchor the definition first, trace how the core mechanism works, "
            f"and connect it to a worked example. *(Tip: Add an OpenAI API key in Settings for deep generative tutoring on any custom problem.)*"
            f"{context_snippet}"
        )
        hints = [
            f"Hint 1: Identify the key terms or given quantities in '{query}'.",
            f"Hint 2: Connect the problem to a foundational principle or formula in {subject}.",
            "Hint 3: Work through one intermediate step and check whether the units or logic stay consistent.",
        ]
        practice_q = f"Practice Check: Explain the core idea of '{query}' in two sentences and give one concrete example."

    return {
        "title": title,
        "explanation": explanation,
        "steps": steps,
        "hints": hints,
        "practice_question": practice_q,
        "language": language,
        "mode": mode,
        "engine": "builtin-nlp",
    }


def _builtin_generate_quiz(
    topic: str,
    docs: list[DocumentRecord],
    question_type: str,
    difficulty: str,
    count: int,
    language: str,
) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    sentences_with_meta: list[tuple[str, str, int]] = []
    all_keywords: list[str] = []

    for d in docs:
        all_keywords.extend(_top_keywords(d.full_text, top_n=15))
        for p in d.pages:
            for s in _split_sentences(p.get("text", "")):
                if 45 <= len(s) <= 240:
                    sentences_with_meta.append((s, d.filename, p["page_num"]))

    unique_kws = list(dict.fromkeys(all_keywords))
    if not unique_kws:
        base_words = [w for w in tokenize(topic or "study concept memory analysis") if len(w) > 3]
        unique_kws = base_words + ["definition", "mechanism", "application", "principle", "analysis", "evaluation"]

    types_cycle = (
        ["mcq", "short", "broad"]
        if question_type == "mixed"
        else [question_type]
    )

    for i in range(count):
        qtype = types_cycle[i % len(types_cycle)]
        if sentences_with_meta:
            sent, fname, pnum = sentences_with_meta[i % len(sentences_with_meta)]
            source_ref = f"{fname}, Page {pnum}"
            sent_kws = [w for w in tokenize(sent) if len(w) > 3]
            target_kw = sent_kws[0] if sent_kws else unique_kws[i % len(unique_kws)]
        else:
            focus = topic or "the selected subject"
            sent = f"In {focus}, understanding {unique_kws[i % len(unique_kws)]} is essential for solving core problems."
            source_ref = f"Topic: {focus}"
            target_kw = unique_kws[i % len(unique_kws)]

        if qtype == "mcq":
            # Build a fill-in-the-blank MCQ from the sentence
            pattern = re.compile(re.escape(target_kw), re.IGNORECASE)
            blanked = pattern.sub("______", sent, count=1)
            if blanked == sent:
                blanked = f"Which concept best completes this statement? {sent}"
            distractors = [k for k in unique_kws if k.lower() != target_kw.lower()][:3]
            while len(distractors) < 3:
                distractors.append(f"concept_{len(distractors) + 1}")
            options = [target_kw] + distractors[:3]
            # Deterministic rotation so correct answer isn't always option A
            shift = i % 4
            options = options[shift:] + options[:shift]
            questions.append(
                {
                    "id": f"q_{i + 1}",
                    "type": "mcq",
                    "topic": target_kw.title(),
                    "difficulty": difficulty,
                    "question": f"Fill in the blank: {blanked}",
                    "options": options,
                    "correct_answer": target_kw,
                    "keywords": [target_kw],
                    "explanation": f"Original statement ({source_ref}): {sent}",
                    "source_ref": source_ref,
                }
            )
        elif qtype == "short":
            prompt_prefix = (
                "সংক্ষেপে ব্যাখ্যা করো (Short Question):"
                if language in ("bangla", "bilingual")
                else "Briefly explain:"
            )
            questions.append(
                {
                    "id": f"q_{i + 1}",
                    "type": "short",
                    "topic": target_kw.title(),
                    "difficulty": difficulty,
                    "question": f"{prompt_prefix} What is the role of '{target_kw}' in the context of {topic or source_ref}?",
                    "options": [],
                    "correct_answer": sent,
                    "keywords": list(dict.fromkeys([target_kw] + tokenize(sent)[:4])),
                    "explanation": f"Key reference ({source_ref}): {sent}",
                    "source_ref": source_ref,
                }
            )
        else:
            questions.append(
                {
                    "id": f"q_{i + 1}",
                    "type": "broad",
                    "topic": target_kw.title(),
                    "difficulty": difficulty,
                    "question": (
                        f"Broad / Analytical Question: Discuss '{target_kw}' in relation to "
                        f"{topic or source_ref}, including its key mechanism, significance, and an example."
                    ),
                    "options": [],
                    "correct_answer": sent,
                    "keywords": list(dict.fromkeys([target_kw] + tokenize(sent)[:5])),
                    "explanation": f"A strong broad answer defines {target_kw}, explains its context ({source_ref}), and gives an applied example.",
                    "source_ref": source_ref,
                }
            )

    return questions


def _builtin_flashcards(
    topic: str, docs: list[DocumentRecord], language: str
) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []
    if docs:
        for d in docs:
            for sent, pnum in _extractive_summary(d.pages, max_sentences=6):
                kws = _top_keywords(sent, top_n=2)
                term = kws[0].title() if kws else f"Concept (p.{pnum})"
                cards.append(
                    {
                        "front": f"What should you know about '{term}'?",
                        "back": f"{sent} (Source: {d.filename}, Page {pnum})",
                        "tag": d.filename,
                    }
                )
    if not cards:
        focus = topic or "Effective Study"
        for idx, k in enumerate(["Definition", "Core Mechanism", "Key Example", "Common Mistake", "Exam Tip"], start=1):
            front = f"{focus} — Card {idx}: {k}"
            back = (
                f"{focus}-এর {k} নিজের ভাষায় মনে করো এবং মূল সূত্র/তথ্য যাচাই করো।"
                if language == "bangla"
                else f"Review the {k.lower()} of {focus} and connect it to one concrete problem."
            )
            cards.append({"front": front, "back": back, "tag": focus})
    return cards[:10]


def _builtin_mindmap(topic: str, docs: list[DocumentRecord]) -> tuple[str, str]:
    root = re.sub(r"[^a-zA-Z0-9\s\-]", "", topic or (docs[0].filename if docs else "Study Topic"))[:36] or "Study Topic"
    kws: list[str] = []
    for d in docs:
        kws.extend(_top_keywords(d.full_text, top_n=8))
    if not kws:
        kws = ["Core Definitions", "Key Principles", "Worked Examples", "Practice Questions", "Common Pitfalls", "Revision"]
    kws = list(dict.fromkeys(kws))[:6]

    lines = ["flowchart TD", f'    ROOT["{root}"]']
    for idx, kw in enumerate(kws, start=1):
        label = re.sub(r"[^a-zA-Z0-9\s\-]", "", kw.title())[:28] or f"Concept {idx}"
        lines.append(f'    ROOT --> N{idx}["{label}"]')
        lines.append(f'    N{idx} --> N{idx}A["Key Rule"]')
        lines.append(f'    N{idx} --> N{idx}B["Example"]')
    return "\n".join(lines), f"Generated concept map for **{root}** with {len(kws)} primary branches."


def _builtin_structured_tool(
    tool_type: str, topic: str, docs: list[DocumentRecord], language: str
) -> str:
    focus = topic or (docs[0].filename if docs else "Study Topic")
    kws = _top_keywords(" ".join(d.full_text for d in docs) + " " + focus, top_n=8)
    bullets = []
    for d in docs:
        for s, pnum in _extractive_summary(d.pages, max_sentences=4):
            bullets.append(f"- {s} *(Page {pnum})*")

    if tool_type == "assignment":
        return (
            f"### Assignment Outline: {focus}\n\n"
            f"1. **Title & Thesis:** Clear scope investigating {', '.join(kws[:3]) or focus}.\n"
            f"2. **Introduction:** Background context, problem statement, and objectives.\n"
            f"3. **Literature / Concept Analysis:** Detailed discussion of {', '.join(kws[2:6]) or 'key theories'}.\n"
            f"4. **Case Study / Examples:** Apply concepts to real scenarios.\n"
            f"5. **Conclusion & References:** Synthesize findings and cite primary sources.\n"
        )
    if tool_type == "presentation":
        return (
            f"### Presentation Deck Plan: {focus}\n\n"
            f"- **Slide 1 — Title & Hook:** {focus} + motivating question\n"
            f"- **Slide 2 — Learning Objectives:** 3 takeaways for the audience\n"
            f"- **Slide 3 — Core Concepts:** {', '.join(kws[:4]) or focus}\n"
            f"- **Slide 4 — Visual / Diagram:** Flowchart comparing key ideas\n"
            f"- **Slide 5 — Real-World Example:** Walkthrough & metrics\n"
            f"- **Slide 6 — Summary & Q&A:** Recap + discussion prompt\n"
        )
    header = "### স্টাডি নোটস (Study Notes)" if language in ("bangla", "bilingual") else "### Structured Study Notes"
    body = "\n".join(bullets) if bullets else f"- Core focus: **{focus}**\n- Key terms: {', '.join(kws) or focus}\n- Review examples and self-test with flashcards."
    return f"{header}: {focus}\n\n{body}"
