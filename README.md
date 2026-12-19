# ScholarAI — Web-Based AI Learning Assistant

A web-based AI learning assistant built with **Python (Flask)**, **NLP / Retrieval-Augmented Generation (RAG)**, **HTML5 / CSS3 / JavaScript**, **Chart.js**, and **Mermaid.js**.

> **v1 Storage Architecture:** No traditional database is required in v1. Uploaded PDFs, extracted chunks, embeddings, and active quizzes live in temporary server **Flask sessions** (`services/session_store.py`), while study schedules, syllabus progress, quiz history, daily goals, badges, and theme settings persist in **browser `localStorage`** (`static/js/storage.js`). The storage layer is isolated for easy future database expansion (SQLite/PostgreSQL).

---

## Core Modules

1. **Module 1 — AI Document Intelligence**
   - Upload single or multiple PDFs (`pypdf`, optional `PyMuPDF` + `pytesseract` OCR for scanned pages)
   - Page-aware chunking & RAG semantic retrieval (OpenAI embeddings when configured, built-in TF-IDF fallback otherwise)
   - Q&A with source/page citations, document summarization, and multi-PDF comparison
2. **Module 2 — AI Personal Tutor**
   - Step-by-step explanations, worked examples, and progressive hints for guided problem-solving (math, science, theory)
   - **Bangla–English** bilingual mode alongside English and Bangla modes
3. **Module 3 — Smart Exam Preparation**
   - Generate MCQs, short questions, and broad/essay questions from PDFs or topics
   - Timed exam mode with countdown timer, automatic grading, feedback, and explanations
   - Previous question paper analyzer to detect frequent topics and question patterns
4. **Module 4 — Personalized Learning**
   - Daily/weekly study planner + AI schedule generator
   - Syllabus coverage tracker, weak-topic detection, adaptive quiz difficulty, and spaced-repetition revision schedule
5. **Module 5 — Smart Learning Tools**
   - Interactive flashcards, structured notes, Mermaid mind maps/flowcharts, assignment outlines, and presentation plans
   - Lecture audio transcription (OpenAI Whisper API + live browser Web Speech API dictation) and handwritten note recognition (OpenAI Vision / Tesseract OCR)
6. **Module 6 — Progress & User Interface**
   - Chart.js analytics dashboard (subject-wise scores, score trend, syllabus coverage)
   - Daily goals, achievement badges, Pomodoro study timer, copy/download exports, light/dark themes, and responsive desktop/mobile UI

---

## Quick Start (VS Code + Virtual Environment)

```powershell
# 1. Open project folder in VS Code and activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies (if using a fresh venv)
pip install -r requirements.txt

# 3. Optional: Configure environment variables for OpenAI API
copy .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-... (or set it per-session in the UI Settings modal)

# 4. Run the Flask server
python app.py
```

Open `http://127.0.0.1:5050` in your browser.

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
