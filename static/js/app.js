/**
 * Main Frontend Application Controller for ScholarAI (Modules 1-6).
 */
let appState = window.BrowserStorage.load();
let sessionDocs = [];
let activeQuiz = null;
let examTimerInterval = null;
let lastToolRawMarkdown = "";
let speechRecognition = null;

const TAB_META = {
  dashboard: ["Progress Dashboard & Quick Start", "No database required — temporary session + browser storage active"],
  documents: ["Module 1: AI Document Intelligence", "Upload PDFs, ask RAG questions with page citations, summarize & compare"],
  tutor: ["Module 2: AI Personal Tutor", "Step-by-step explanations, progressive hints & Bangla–English bilingual mode"],
  exam: ["Module 3: Smart Exam Preparation", "Generate MCQs/short/broad exams, timed mode & past paper analysis"],
  planner: ["Module 4: Personalized Learning", "Study schedules, syllabus tracking, weak-topic detection & adaptive difficulty"],
  tools: ["Module 5: Smart Learning Tools", "Flashcards, notes, mind maps, outlines, audio & handwriting tools"],
};

document.addEventListener("DOMContentLoaded", async () => {
  applyTheme(appState.theme);
  const langSelect = document.getElementById("global-language");
  if (langSelect) langSelect.value = appState.language || "english";

  if (typeof mermaid !== "undefined") {
    mermaid.initialize({ startOnLoad: false, theme: "default" });
  }

  window.PomodoroTimer.init((mins) => {
    appState.dailyLog.studyMinutes += mins;
    saveAndRefreshDashboard();
    showToast(`Logged ${mins} focus minutes to today's goal!`);
  });

  bindEvents();
  await refreshServerStatus();
  await refreshDocuments();
  renderPlanner();
  renderSyllabus();
  await refreshAdaptiveInsights();
  renderDashboard();
});

function bindEvents() {
  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    appState.theme = appState.theme === "dark" ? "light" : "dark";
    applyTheme(appState.theme);
    window.BrowserStorage.save(appState);
    window.ScholarCharts.renderDashboard(appState);
  });

  document.getElementById("global-language")?.addEventListener("change", (e) => {
    appState.language = e.target.value;
    if (appState.language !== "english") {
      appState.stats.bilingualUsed += 1;
    }
    saveAndRefreshDashboard();
  });

  // Settings Modal
  document.getElementById("setting-provider")?.addEventListener("change", applyProviderPreset);
  document.getElementById("btn-save-settings")?.addEventListener("click", saveSettings);

  // Module 1: Documents
  document.getElementById("btn-upload-pdfs")?.addEventListener("click", uploadPdfs);
  document.getElementById("btn-clear-docs")?.addEventListener("click", clearSessionDocs);
  document.getElementById("btn-ask-docs")?.addEventListener("click", askDocs);
  document.getElementById("btn-summarize-doc")?.addEventListener("click", summarizeSelectedDoc);
  document.getElementById("btn-compare-docs")?.addEventListener("click", compareSelectedDocs);

  // Module 2: Tutor
  document.getElementById("btn-tutor-ask")?.addEventListener("click", askTutor);

  // Module 3: Exam & Past Papers
  document.getElementById("btn-generate-exam")?.addEventListener("click", generateExam);
  document.getElementById("btn-submit-exam")?.addEventListener("click", submitExam);
  document.getElementById("btn-analyze-papers")?.addEventListener("click", analyzePastPapers);

  // Module 4: Planner & Syllabus
  document.getElementById("btn-generate-plan")?.addEventListener("click", generateStudyPlan);
  document.getElementById("btn-add-manual-task")?.addEventListener("click", addManualTask);
  document.getElementById("btn-add-syllabus")?.addEventListener("click", addSyllabusItem);
  document.getElementById("btn-refresh-adaptive")?.addEventListener("click", refreshAdaptiveInsights);

  // Module 5: Smart Learning Tools
  document.getElementById("btn-run-tool")?.addEventListener("click", runLearningTool);
  document.getElementById("btn-upload-audio")?.addEventListener("click", uploadAudioFile);
  document.getElementById("btn-live-mic")?.addEventListener("click", toggleLiveMic);
  document.getElementById("btn-format-transcript")?.addEventListener("click", formatTranscript);
  document.getElementById("btn-scan-handwriting")?.addEventListener("click", scanHandwriting);
}

// ------------------------------------------------------------------
// Navigation & UI Utilities
// ------------------------------------------------------------------
function switchTab(tabName) {
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
  document.getElementById(`tab-${tabName}`)?.classList.add("active");
  document.querySelector(`.nav-item[data-tab="${tabName}"]`)?.classList.add("active");

  const meta = TAB_META[tabName] || ["ScholarAI", ""];
  document.getElementById("page-title").textContent = meta[0];
  document.getElementById("page-subtitle").textContent = meta[1];
  toggleSidebar(false);

  if (tabName === "dashboard") {
    renderDashboard();
  }
}

function switchSubtab(scope, subName) {
  const parent = document.getElementById(`tab-${scope}`);
  if (!parent) return;
  parent.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
  parent.querySelectorAll(".subtab-panel").forEach((p) => p.classList.remove("active"));
  parent.querySelector(`.subtab-btn[onclick*="'${subName}'"]`)?.classList.add("active");
  document.getElementById(`${scope}-sub-${subName}`)?.classList.add("active");
}

function toggleSidebar(open) {
  document.getElementById("sidebar")?.classList.toggle("open", open);
  document.getElementById("sidebar-backdrop")?.classList.toggle("open", open);
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const btn = document.getElementById("theme-toggle");
  if (btn) btn.textContent = theme === "dark" ? "☀️ Light" : "🌙 Dark";
}

function openSettingsModal() {
  document.getElementById("goal-minutes").value = appState.dailyGoals.minutesTarget;
  document.getElementById("goal-quizzes").value = appState.dailyGoals.quizzesTarget;
  document.getElementById("goal-cards").value = appState.dailyGoals.flashcardsTarget;
  document.getElementById("settings-modal")?.classList.remove("hidden");
}

function closeSettingsModal() {
  document.getElementById("settings-modal")?.classList.add("hidden");
}

const PROVIDER_PRESETS = {
  builtin: { base_url: "", model: "", keyPlaceholder: "No key needed — Built-in NLP active" },
  gemini: {
    base_url: "https://generativelanguage.googleapis.com/v1beta/openai/",
    model: "gemini-3.5-flash-lite",
    keyPlaceholder: "Paste free Gemini API key from aistudio.google.com",
  },
  groq: {
    base_url: "https://api.groq.com/openai/v1",
    model: "llama-3.3-70b-versatile",
    keyPlaceholder: "Paste free Groq API key from console.groq.com",
  },
  ollama: {
    base_url: "http://localhost:11434/v1",
    model: "llama3.2",
    keyPlaceholder: "ollama (any text works for local Ollama)",
  },
  openai: {
    base_url: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
    keyPlaceholder: "sk-...",
  },
};

function applyProviderPreset() {
  const provider = document.getElementById("setting-provider")?.value || "builtin";
  const preset = PROVIDER_PRESETS[provider] || PROVIDER_PRESETS.builtin;
  const baseEl = document.getElementById("setting-base-url");
  const modelEl = document.getElementById("setting-model");
  const keyEl = document.getElementById("setting-api-key");
  if (baseEl) baseEl.value = preset.base_url;
  if (modelEl) modelEl.value = preset.model;
  if (keyEl) {
    keyEl.placeholder = preset.keyPlaceholder;
    if (provider === "ollama" && !keyEl.value) keyEl.value = "ollama";
    if (provider === "builtin") keyEl.value = "";
  }
}

async function saveSettings() {
  const provider = document.getElementById("setting-provider")?.value || "builtin";
  const baseUrl = document.getElementById("setting-base-url")?.value.trim() || "";
  const model = document.getElementById("setting-model")?.value.trim() || "";
  const apiKey = document.getElementById("setting-api-key").value.trim();
  appState.dailyGoals = {
    minutesTarget: Math.max(10, Number(document.getElementById("goal-minutes").value || 60)),
    quizzesTarget: Math.max(1, Number(document.getElementById("goal-quizzes").value || 2)),
    flashcardsTarget: Math.max(1, Number(document.getElementById("goal-cards").value || 10)),
  };
  saveAndRefreshDashboard();

  await fetchJson("/api/settings", {
    method: "POST",
    body: JSON.stringify({
      provider,
      base_url: baseUrl,
      model,
      openai_api_key: provider === "builtin" ? "" : apiKey,
    }),
  });
  await refreshServerStatus();
  closeSettingsModal();
  showToast("Settings saved for this session.");
}

function showToast(msg) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
}

async function fetchJson(url, options = {}) {
  const headers = options.body instanceof FormData ? {} : { "Content-Type": "application/json" };
  const resp = await fetch(url, { ...options, headers: { ...headers, ...(options.headers || {}) } });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error || `Request failed (${resp.status})`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderSimpleMarkdown(md) {
  const escaped = escapeHtml(md);
  return escaped
    .replace(/^### (.*)$/gm, "<h4>$1</h4>")
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/^- (.*)$/gm, "<li>$1</li>")
    .replace(/(<li>.*<\/li>)/gs, "<ul>$1</ul>")
    .replace(/\n/g, "<br>");
}

function copyTextFrom(elementId) {
  const el = document.getElementById(elementId);
  if (!el) return;
  navigator.clipboard?.writeText(el.innerText || el.textContent || "");
  showToast("Copied to clipboard!");
}

function downloadTextFrom(elementId, filename) {
  const el = document.getElementById(elementId);
  if (!el) return;
  downloadString(el.innerText || el.textContent || "", filename);
}

function downloadToolOutput() {
  const content = lastToolRawMarkdown || document.getElementById("tool-output-area")?.innerText || "";
  downloadString(content, "study-resource.md");
}

function downloadString(text, filename) {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

async function refreshServerStatus() {
  try {
    const info = await fetchJson("/api/status");
    const pill = document.getElementById("engine-status-pill");
    if (pill) {
      pill.textContent = info.has_api_key
        ? `Engine: ${(info.ai_engine || "LLM").toUpperCase()} Connected`
        : "Engine: Built-in NLP";
    }
    const ocrHint = document.getElementById("ocr-cap-hint");
    if (ocrHint) {
      ocrHint.textContent = info.capabilities?.tesseract_ocr
        ? "Tesseract OCR Ready"
        : "Tesseract optional";
    }
  } catch {
    // ignore
  }
}

// ------------------------------------------------------------------
// Module 1: AI Document Intelligence
// ------------------------------------------------------------------
async function refreshDocuments() {
  const data = await fetchJson("/api/docs");
  sessionDocs = data.documents || [];
  renderDocuments();
  document.getElementById("kpi-docs").textContent = sessionDocs.length;
}

function renderDocuments() {
  const container = document.getElementById("doc-list");
  if (!container) return;
  if (!sessionDocs.length) {
    container.innerHTML = `<p class="muted">No PDFs uploaded in this session yet.</p>`;
    return;
  }
  container.innerHTML = sessionDocs
    .map(
      (doc) => `
      <div class="doc-item">
        <label>
          <input type="checkbox" class="doc-select-cb" value="${escapeHtml(doc.doc_id)}" checked />
          <div>
            <strong>${escapeHtml(doc.filename)}</strong>
            <div class="muted">${doc.page_count} pages • ${doc.chunk_count} chunks • ${escapeHtml(doc.extraction_method)}</div>
          </div>
        </label>
        <button class="btn btn-ghost btn-sm" onclick="deleteDoc('${escapeHtml(doc.doc_id)}')">🗑️</button>
      </div>`
    )
    .join("");
}

function getSelectedDocIds() {
  return Array.from(document.querySelectorAll(".doc-select-cb:checked")).map((cb) => cb.value);
}

async function uploadPdfs() {
  const input = document.getElementById("pdf-upload-input");
  const files = input?.files;
  if (!files || !files.length) {
    showToast("Please select one or more PDF files first.");
    return;
  }
  const form = new FormData();
  for (const f of files) form.append("files", f);
  form.append("use_ocr", document.getElementById("pdf-ocr-toggle")?.checked ? "true" : "false");

  try {
    const res = await fetchJson("/api/docs/upload", { method: "POST", body: form });
    appState.stats.pdfsUploaded += (res.uploaded || []).length;
    saveAndRefreshDashboard();
    await refreshDocuments();
    input.value = "";
    showToast(`Uploaded ${res.uploaded.length} PDF(s)!`);
  } catch (err) {
    showToast(err.message);
  }
}

async function deleteDoc(docId) {
  await fetchJson(`/api/docs/${docId}`, { method: "DELETE" });
  await refreshDocuments();
  showToast("Removed PDF from session.");
}

async function clearSessionDocs() {
  await fetchJson("/api/docs/clear", { method: "POST" });
  await refreshDocuments();
  showToast("Cleared session documents.");
}

async function askDocs() {
  const question = document.getElementById("doc-question-input").value.trim();
  const docIds = getSelectedDocIds();
  if (!question) return showToast("Enter a question first.");
  try {
    const res = await fetchJson("/api/docs/ask", {
      method: "POST",
      body: JSON.stringify({ question, doc_ids: docIds, language: appState.language }),
    });
    showDocOutput(`RAG Answer (${res.engine})`, res.answer, res.citations || []);
  } catch (err) {
    showToast(err.message);
  }
}

async function summarizeSelectedDoc() {
  const docIds = getSelectedDocIds();
  try {
    const res = await fetchJson("/api/docs/summarize", {
      method: "POST",
      body: JSON.stringify({ doc_id: docIds[0] || null, language: appState.language }),
    });
    showDocOutput(`Summary: ${res.filename} (${res.engine})`, res.summary, []);
  } catch (err) {
    showToast(err.message);
  }
}

async function compareSelectedDocs() {
  const docIds = getSelectedDocIds();
  try {
    const res = await fetchJson("/api/docs/compare", {
      method: "POST",
      body: JSON.stringify({ doc_ids: docIds, language: appState.language }),
    });
    showDocOutput(`Multi-PDF Comparison (${res.engine})`, res.comparison, []);
  } catch (err) {
    showToast(err.message);
  }
}

function showDocOutput(meta, markdownText, citations) {
  document.getElementById("doc-result-box")?.classList.remove("hidden");
  document.getElementById("doc-result-meta").textContent = meta;
  document.getElementById("doc-result-text").innerHTML = renderSimpleMarkdown(markdownText);

  const citBox = document.getElementById("doc-citations-list");
  citBox.innerHTML = citations.length
    ? `<h4>Source References</h4>` +
      citations
        .map(
          (c) => `
          <div class="citation-card">
            <strong>${escapeHtml(c.filename)} — Page ${c.page_num}</strong> (relevance ${c.score})
            <div class="muted">${escapeHtml(c.snippet)}</div>
          </div>`
        )
        .join("")
    : "";
}

// ------------------------------------------------------------------
// Module 2: AI Personal Tutor
// ------------------------------------------------------------------
async function askTutor() {
  const query = document.getElementById("tutor-query").value.trim();
  const subject = document.getElementById("tutor-subject").value;
  const mode = document.getElementById("tutor-mode").value;
  const useDocs = document.getElementById("tutor-use-docs").checked;
  if (!query) return showToast("Enter a topic or problem for the tutor.");

  try {
    const res = await fetchJson("/api/tutor/explain", {
      method: "POST",
      body: JSON.stringify({
        query,
        subject,
        mode,
        language: appState.language,
        use_docs: useDocs,
      }),
    });
    appState.stats.tutorQuestions += 1;
    if (appState.language !== "english") appState.stats.bilingualUsed += 1;
    saveAndRefreshDashboard();

    const stepsHtml = (res.steps || [])
      .map((s, idx) => `<div class="step-item"><strong>Step ${idx + 1}:</strong> ${renderSimpleMarkdown(s)}</div>`)
      .join("");
    const hintsHtml = (res.hints || [])
      .map(
        (h, idx) => `
        <div class="hint-item ${mode === "guided" ? "locked" : ""}" id="tutor-hint-${idx}">
          ${renderSimpleMarkdown(h)}
        </div>`
      )
      .join("");

    document.getElementById("tutor-output-wrap").innerHTML = `
      <div class="tag">${escapeHtml(res.engine)} • ${escapeHtml(res.language)}</div>
      <h4>${escapeHtml(res.title || "Tutor Explanation")}</h4>
      <div>${renderSimpleMarkdown(res.explanation || "")}</div>
      <div class="sub-section">
        <h4>Step-by-Step Walkthrough</h4>
        ${stepsHtml}
      </div>
      <div class="sub-section">
        <div class="card-header">
          <h4>💡 Guided Hints</h4>
          ${mode === "guided" ? `<button class="btn btn-ghost btn-sm" onclick="revealNextHint()">Reveal Hint</button>` : ""}
        </div>
        ${hintsHtml}
      </div>
      ${
        res.practice_question
          ? `<div class="citation-card"><strong>Practice Check:</strong> ${escapeHtml(res.practice_question)}</div>`
          : ""
      }
    `;
  } catch (err) {
    showToast(err.message);
  }
}

function revealNextHint() {
  const locked = document.querySelector(".hint-item.locked");
  if (locked) {
    locked.classList.remove("locked");
  } else {
    showToast("All hints revealed!");
  }
}

// ------------------------------------------------------------------
// Module 3: Smart Exam Preparation
// ------------------------------------------------------------------
async function generateExam() {
  const subject = document.getElementById("exam-subject").value.trim() || "General";
  const topic = document.getElementById("exam-topic").value.trim();
  const questionType = document.getElementById("exam-type").value;
  let difficulty = document.getElementById("exam-difficulty").value;
  const count = Number(document.getElementById("exam-count").value || 5);
  const timerMins = Number(document.getElementById("exam-timer-mins").value || 0);
  const usePdfs = document.getElementById("exam-use-pdfs").checked;

  if (difficulty === "adaptive") {
    const rec = await fetchJson("/api/learning/recommendations", {
      method: "POST",
      body: JSON.stringify({ quiz_history: appState.quizHistory }),
    });
    difficulty = rec.adaptive_difficulty || "medium";
  }

  try {
    const res = await fetchJson("/api/exam/generate", {
      method: "POST",
      body: JSON.stringify({
        subject,
        topic,
        question_type: questionType,
        difficulty,
        count,
        doc_ids: usePdfs ? null : [],
        language: appState.language,
      }),
    });
    activeQuiz = res;
    renderActiveQuiz(res, timerMins);
  } catch (err) {
    showToast(err.message);
  }
}

function renderActiveQuiz(quiz, timerMins) {
  document.getElementById("exam-result-card")?.classList.add("hidden");
  document.getElementById("active-exam-card")?.classList.remove("hidden");
  document.getElementById("active-exam-title").textContent = `${quiz.subject} (${quiz.difficulty.toUpperCase()}) • ${quiz.questions.length} Questions`;

  const container = document.getElementById("exam-questions-container");
  container.innerHTML = quiz.questions
    .map((q, idx) => {
      if (q.type === "mcq" && q.options?.length) {
        const opts = q.options
          .map(
            (opt) => `
            <label class="option-label">
              <input type="radio" name="ans_${escapeHtml(q.id)}" value="${escapeHtml(opt)}" />
              <span>${escapeHtml(opt)}</span>
            </label>`
          )
          .join("");
        return `
          <div class="question-card">
            <div class="tag">Q${idx + 1} • MCQ • ${escapeHtml(q.topic)}</div>
            <p><strong>${escapeHtml(q.question)}</strong></p>
            ${opts}
            <small class="muted">${escapeHtml(q.source_ref || "")}</small>
          </div>`;
      }
      return `
        <div class="question-card">
          <div class="tag">Q${idx + 1} • ${escapeHtml(q.type.toUpperCase())} • ${escapeHtml(q.topic)}</div>
          <p><strong>${escapeHtml(q.question)}</strong></p>
          <textarea rows="3" id="ans_text_${escapeHtml(q.id)}" placeholder="Write your answer here..."></textarea>
          <small class="muted">${escapeHtml(q.source_ref || "")}</small>
        </div>`;
    })
    .join("");

  clearInterval(examTimerInterval);
  const badge = document.getElementById("exam-countdown");
  if (timerMins > 0) {
    let secs = timerMins * 60;
    badge.classList.remove("hidden");
    const updateClock = () => {
      const m = String(Math.floor(secs / 60)).padStart(2, "0");
      const s = String(secs % 60).padStart(2, "0");
      badge.textContent = `⏱️ ${m}:${s}`;
    };
    updateClock();
    examTimerInterval = setInterval(() => {
      secs -= 1;
      updateClock();
      if (secs <= 0) {
        clearInterval(examTimerInterval);
        showToast("Time is up! Auto-submitting exam...");
        submitExam();
      }
    }, 1000);
  } else {
    badge.classList.add("hidden");
  }
}

async function submitExam() {
  if (!activeQuiz) return;
  clearInterval(examTimerInterval);
  const answers = {};
  for (const q of activeQuiz.questions) {
    if (q.type === "mcq") {
      const checked = document.querySelector(`input[name="ans_${q.id}"]:checked`);
      answers[q.id] = checked ? checked.value : "";
    } else {
      answers[q.id] = document.getElementById(`ans_text_${q.id}`)?.value || "";
    }
  }

  try {
    const evalRes = await fetchJson("/api/exam/evaluate", {
      method: "POST",
      body: JSON.stringify({ quiz_id: activeQuiz.quiz_id, answers }),
    });

    appState.quizHistory.push({
      quiz_id: evalRes.quiz_id,
      subject: evalRes.subject,
      percentage: evalRes.percentage,
      weak_topics: evalRes.weak_topics,
      timestamp: new Date().toISOString(),
    });
    appState.dailyLog.quizzesDone += 1;
    saveAndRefreshDashboard();
    await refreshAdaptiveInsights();

    const resultCard = document.getElementById("exam-result-card");
    resultCard.classList.remove("hidden");
    resultCard.innerHTML = `
      <div class="card-header">
        <h3>📊 Exam Evaluation: ${evalRes.percentage}% (${evalRes.raw_score}/${evalRes.total_questions})</h3>
        <span class="tag">Next Adaptive Difficulty: ${escapeHtml(evalRes.next_adaptive_difficulty.toUpperCase())}</span>
      </div>
      ${evalRes.results
        .map(
          (r, i) => `
          <div class="question-card">
            <strong>Q${i + 1}: ${r.is_correct ? "✅ Correct" : "❌ Needs Review"} (${r.score * 100}%)</strong>
            <p>${escapeHtml(r.question)}</p>
            <div class="muted"><strong>Your answer:</strong> ${escapeHtml(r.submitted || "(blank)")}</div>
            <div class="muted"><strong>Model answer:</strong> ${escapeHtml(r.correct_answer)}</div>
            <div class="citation-card">${escapeHtml(r.feedback)} — ${escapeHtml(r.explanation)}</div>
          </div>`
        )
        .join("")}
    `;
    showToast(`Quiz graded: ${evalRes.percentage}%`);
  } catch (err) {
    showToast(err.message);
  }
}

async function analyzePastPapers() {
  const files = document.getElementById("past-paper-files")?.files;
  const text = document.getElementById("past-paper-text").value;
  const form = new FormData();
  form.append("text", text);
  if (files) {
    for (const f of files) form.append("files", f);
  }
  try {
    const res = await fetchJson("/api/exam/analyze-papers", { method: "POST", body: form });
    const topicsHtml = (res.frequent_topics || [])
      .map((t) => `<span class="tag">${escapeHtml(t.topic)} (${t.frequency}x • ${t.priority})</span>`)
      .join(" ");
    document.getElementById("past-paper-results").innerHTML = `
      <p><strong>Questions Detected:</strong> ${res.total_questions_detected}</p>
      <div class="btn-row" style="margin-bottom:10px;">${topicsHtml || "No recurring keywords found."}</div>
      <ul>${(res.recommendations || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>
    `;
    window.ScholarCharts.renderPastPaperChart(res.frequent_topics || []);
  } catch (err) {
    showToast(err.message);
  }
}

// ------------------------------------------------------------------
// Module 4: Personalized Learning (Planner, Syllabus, Adaptive)
// ------------------------------------------------------------------
async function generateStudyPlan() {
  const subjects = document.getElementById("plan-subjects").value;
  const examDate = document.getElementById("plan-exam-date").value;
  const hours = Number(document.getElementById("plan-hours").value || 3);
  const weakTopics = [];
  for (const q of appState.quizHistory) {
    for (const w of q.weak_topics || []) weakTopics.push(w.topic);
  }

  try {
    const res = await fetchJson("/api/planner/generate", {
      method: "POST",
      body: JSON.stringify({ subjects, exam_date: examDate, daily_hours: hours, weak_topics: weakTopics }),
    });
    const newTasks = [];
    for (const day of res.schedule || []) {
      for (const t of day.tasks) {
        newTasks.push({
          id: `task_${Math.random().toString(36).slice(2, 9)}`,
          label: `[${day.day_label}] ${t.title} (${t.minutes}m)`,
          done: false,
        });
      }
    }
    appState.plannerTasks = newTasks;
    window.BrowserStorage.save(appState);
    renderPlanner();
    showToast(`Generated ${res.schedule.length}-day study schedule!`);
  } catch (err) {
    showToast(err.message);
  }
}

function addManualTask() {
  const input = document.getElementById("manual-task-input");
  const val = input.value.trim();
  if (!val) return;
  appState.plannerTasks.unshift({
    id: `task_${Date.now()}`,
    label: val,
    done: false,
  });
  input.value = "";
  window.BrowserStorage.save(appState);
  renderPlanner();
}

function togglePlannerTask(id) {
  const t = appState.plannerTasks.find((x) => x.id === id);
  if (t) t.done = !t.done;
  window.BrowserStorage.save(appState);
  renderPlanner();
}

function deletePlannerTask(id) {
  appState.plannerTasks = appState.plannerTasks.filter((x) => x.id !== id);
  window.BrowserStorage.save(appState);
  renderPlanner();
}

function renderPlanner() {
  const el = document.getElementById("planner-list");
  if (!el) return;
  if (!appState.plannerTasks.length) {
    el.innerHTML = `<p class="muted">No study tasks yet. Generate an AI schedule or add a task above.</p>`;
    return;
  }
  el.innerHTML = appState.plannerTasks
    .map(
      (t) => `
      <div class="planner-item ${t.done ? "done" : ""}">
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;flex:1;">
          <input type="checkbox" ${t.done ? "checked" : ""} onchange="togglePlannerTask('${t.id}')" />
          <span>${escapeHtml(t.label)}</span>
        </label>
        <button class="btn btn-ghost btn-sm" onclick="deletePlannerTask('${t.id}')">✕</button>
      </div>`
    )
    .join("");
}

function addSyllabusItem() {
  const subj = document.getElementById("syllabus-subject-input").value.trim() || "General";
  const topic = document.getElementById("syllabus-topic-input").value.trim();
  if (!topic) return showToast("Enter a chapter or topic name.");
  appState.syllabusItems.push({
    id: `syl_${Date.now()}`,
    subject: subj,
    topic,
    progress: 0,
  });
  document.getElementById("syllabus-topic-input").value = "";
  saveAndRefreshDashboard();
  renderSyllabus();
}

function updateSyllabusProgress(id, val) {
  const item = appState.syllabusItems.find((s) => s.id === id);
  if (item) item.progress = Number(val);
  saveAndRefreshDashboard();
  renderSyllabus();
}

function renderSyllabus() {
  const el = document.getElementById("syllabus-list");
  if (!el) return;
  el.innerHTML = appState.syllabusItems
    .map(
      (s) => `
      <div class="syllabus-item">
        <div style="flex:1;">
          <strong>${escapeHtml(s.subject)}</strong>: ${escapeHtml(s.topic)} (${s.progress}%)
          <input type="range" min="0" max="100" step="10" value="${s.progress}" onchange="updateSyllabusProgress('${s.id}', this.value)" />
        </div>
      </div>`
    )
    .join("");
}

async function refreshAdaptiveInsights() {
  try {
    const [rec, rev] = await Promise.all([
      fetchJson("/api/learning/recommendations", {
        method: "POST",
        body: JSON.stringify({ quiz_history: appState.quizHistory }),
      }),
      fetchJson("/api/planner/revision", {
        method: "POST",
        body: JSON.stringify({ quiz_history: appState.quizHistory }),
      }),
    ]);

    document.getElementById("adaptive-insights-box").innerHTML = `
      <div class="citation-card">
        <div><strong>Adaptive Difficulty:</strong> ${escapeHtml(rec.adaptive_difficulty.toUpperCase())}</div>
        <ul>${(rec.recommendations || []).map((r) => `<li>${renderSimpleMarkdown(r)}</li>`).join("")}</ul>
      </div>
    `;

    const revEl = document.getElementById("revision-schedule-list");
    const items = rev.revision_schedule || [];
    revEl.innerHTML = items.length
      ? items
          .map(
            (r) => `
            <div class="revision-item">
              <span><strong>${escapeHtml(r.topic)}</strong> (Avg: ${r.average_score}%)</span>
              <span class="tag">${escapeHtml(r.urgency)} • Review ${escapeHtml(r.next_review_date)}</span>
            </div>`
          )
          .join("")
      : `<p class="muted">Complete quizzes to generate smart spaced-repetition revision dates.</p>`;
  } catch {
    // ignore
  }
}

// ------------------------------------------------------------------
// Module 5: Smart Learning Tools
// ------------------------------------------------------------------
async function runLearningTool() {
  const toolType = document.getElementById("tool-type").value;
  const topic = document.getElementById("tool-topic").value.trim();
  const mermaidBox = document.getElementById("mermaid-render-area");
  mermaidBox.classList.add("hidden");
  mermaidBox.innerHTML = "";

  try {
    const res = await fetchJson("/api/tools/generate", {
      method: "POST",
      body: JSON.stringify({ tool_type: toolType, topic, language: appState.language }),
    });
    appState.stats.toolsGenerated += 1;
    saveAndRefreshDashboard();

    const out = document.getElementById("tool-output-area");
    document.getElementById("tool-output-title").textContent = `${toolType.toUpperCase()} (${res.engine})`;

    if (toolType === "flashcards" && res.flashcards) {
      lastToolRawMarkdown = res.flashcards.map((c) => `Q: ${c.front}\nA: ${c.back}`).join("\n\n");
      out.innerHTML = `<div class="flashcard-grid">${res.flashcards
        .map(
          (c, i) => `
          <div class="flashcard" onclick="flipCard(this, ${i})" data-front="${escapeHtml(c.front)}" data-back="${escapeHtml(c.back)}">
            <span class="tag">${escapeHtml(c.tag || "Card")}</span>
            <p class="card-body-text"><strong>${escapeHtml(c.front)}</strong></p>
            <small class="muted">Click to flip</small>
          </div>`
        )
        .join("")}</div>`;
      return;
    }

    if (toolType === "mindmap" && res.mermaid) {
      lastToolRawMarkdown = res.mermaid;
      out.innerHTML = `${renderSimpleMarkdown(res.content || "")}<pre>${escapeHtml(res.mermaid)}</pre>`;
      mermaidBox.classList.remove("hidden");
      if (typeof mermaid !== "undefined") {
        const id = `mmd_${Date.now()}`;
        const { svg } = await mermaid.render(id, res.mermaid);
        mermaidBox.innerHTML = svg;
      } else {
        mermaidBox.textContent = res.mermaid;
      }
      return;
    }

    lastToolRawMarkdown = res.content || "";
    out.innerHTML = renderSimpleMarkdown(lastToolRawMarkdown);
  } catch (err) {
    showToast(err.message);
  }
}

function flipCard(cardEl) {
  const flipped = cardEl.classList.toggle("flipped");
  const body = cardEl.querySelector(".card-body-text");
  if (flipped) {
    body.textContent = cardEl.dataset.back;
    appState.dailyLog.flashcardsReviewed += 1;
    saveAndRefreshDashboard();
  } else {
    body.innerHTML = `<strong>${escapeHtml(cardEl.dataset.front)}</strong>`;
  }
}

async function uploadAudioFile() {
  const f = document.getElementById("audio-upload-input")?.files?.[0];
  if (!f) return showToast("Choose an audio file first.");
  const form = new FormData();
  form.append("audio", f);
  try {
    const res = await fetchJson("/api/tools/transcribe", { method: "POST", body: form });
    if (res.transcript) {
      document.getElementById("transcript-box").value = res.transcript;
      lastToolRawMarkdown = res.notes || res.transcript;
      document.getElementById("tool-output-area").innerHTML = renderSimpleMarkdown(lastToolRawMarkdown);
    } else {
      showToast(res.message || "Transcription unavailable.");
    }
  } catch (err) {
    showToast(err.message);
  }
}

function toggleLiveMic() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    return showToast("Live browser speech recognition is supported in Chrome/Edge.");
  }
  const btn = document.getElementById("btn-live-mic");
  if (speechRecognition) {
    speechRecognition.stop();
    speechRecognition = null;
    btn.textContent = "🎤 Start Live Dictation";
    return;
  }
  speechRecognition = new SpeechRec();
  speechRecognition.continuous = true;
  speechRecognition.interimResults = false;
  speechRecognition.onresult = (event) => {
    const box = document.getElementById("transcript-box");
    for (let i = event.resultIndex; i < event.results.length; i++) {
      if (event.results[i].isFinal) {
        box.value = `${box.value} ${event.results[i][0].transcript}`.trim();
      }
    }
  };
  speechRecognition.onend = () => {
    speechRecognition = null;
    btn.textContent = "🎤 Start Live Dictation";
  };
  speechRecognition.start();
  btn.textContent = "⏹️ Stop Dictation";
}

async function formatTranscript() {
  const transcript = document.getElementById("transcript-box").value.trim();
  if (!transcript) return showToast("Record or paste a transcript first.");
  try {
    const res = await fetchJson("/api/tools/format-transcript", {
      method: "POST",
      body: JSON.stringify({ transcript, language: appState.language }),
    });
    lastToolRawMarkdown = res.notes;
    document.getElementById("tool-output-area").innerHTML = renderSimpleMarkdown(res.notes);
  } catch (err) {
    showToast(err.message);
  }
}

async function scanHandwriting() {
  const f = document.getElementById("handwriting-input")?.files?.[0];
  if (!f) return showToast("Select an image of handwritten notes first.");
  const form = new FormData();
  form.append("image", f);
  try {
    const res = await fetchJson("/api/tools/handwriting", { method: "POST", body: form });
    lastToolRawMarkdown = res.text;
    document.getElementById("tool-output-area").innerHTML = renderSimpleMarkdown(res.text);
  } catch (err) {
    showToast(err.message);
  }
}

// ------------------------------------------------------------------
// Module 6: Progress Dashboard, Daily Goals & Badges
// ------------------------------------------------------------------
function saveAndRefreshDashboard() {
  window.BrowserStorage.save(appState);
  renderDashboard();
}

function renderDashboard() {
  const quizzes = appState.quizHistory || [];
  const avg = quizzes.length
    ? Math.round(quizzes.reduce((a, q) => a + Number(q.percentage || 0), 0) / quizzes.length)
    : 0;

  document.getElementById("kpi-docs").textContent = sessionDocs.length;
  document.getElementById("kpi-quizzes").textContent = quizzes.length;
  document.getElementById("kpi-avg-score").textContent = `${avg}%`;
  document.getElementById("kpi-study-mins").textContent = `${appState.dailyLog.studyMinutes}m`;
  document.getElementById("pomo-today-mins").textContent = appState.dailyLog.studyMinutes;

  // Daily goals
  const goals = [
    {
      label: "Study Minutes",
      current: appState.dailyLog.studyMinutes,
      target: appState.dailyGoals.minutesTarget,
    },
    {
      label: "Quizzes Completed",
      current: appState.dailyLog.quizzesDone,
      target: appState.dailyGoals.quizzesTarget,
    },
    {
      label: "Flashcards Reviewed",
      current: appState.dailyLog.flashcardsReviewed,
      target: appState.dailyGoals.flashcardsTarget,
    },
  ];
  document.getElementById("daily-goals-container").innerHTML = goals
    .map((g) => {
      const pct = Math.min(100, Math.round((g.current / Math.max(1, g.target)) * 100));
      return `
        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:0.88rem;">
            <strong>${g.label}</strong>
            <span>${g.current} / ${g.target} (${pct}%)</span>
          </div>
          <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
        </div>`;
    })
    .join("");

  // Badges
  const badges = window.BrowserStorage.computeBadges(appState);
  const unlockedCount = badges.filter((b) => b.unlocked).length;
  document.getElementById("badge-count-label").textContent = `${unlockedCount} / ${badges.length} unlocked`;
  document.getElementById("badges-container").innerHTML = badges
    .map(
      (b) => `
      <div class="badge-item ${b.unlocked ? "unlocked" : ""}" title="${escapeHtml(b.desc)}">
        <span class="badge-emoji">${b.emoji}</span>
        <strong>${escapeHtml(b.title)}</strong>
        <div class="muted">${escapeHtml(b.desc)}</div>
      </div>`
    )
    .join("");

  window.ScholarCharts.renderDashboard(appState);
}
