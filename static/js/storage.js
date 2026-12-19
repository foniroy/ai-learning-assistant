/**
 * BrowserStorage: Temporary/local persistence in browser localStorage (no database required in v1).
 */
const STORAGE_KEY = "scholar_ai_state_v1";

function todayIso() {
  return new Date().toISOString().slice(0, 10);
}

const DEFAULT_STATE = {
  theme: "light",
  language: "english",
  plannerTasks: [],
  syllabusItems: [
    { id: "syl_1", subject: "Core Subject", topic: "Foundational Concepts", progress: 40 },
    { id: "syl_2", subject: "Core Subject", topic: "Practice & Past Papers", progress: 15 },
  ],
  quizHistory: [],
  dailyGoals: {
    minutesTarget: 60,
    quizzesTarget: 2,
    flashcardsTarget: 10,
  },
  dailyLog: {
    date: todayIso(),
    studyMinutes: 0,
    quizzesDone: 0,
    flashcardsReviewed: 0,
  },
  stats: {
    pdfsUploaded: 0,
    tutorQuestions: 0,
    bilingualUsed: 0,
    toolsGenerated: 0,
  },
};

window.BrowserStorage = {
  load() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return structuredClone(DEFAULT_STATE);
      const parsed = JSON.parse(raw);
      const merged = {
        ...structuredClone(DEFAULT_STATE),
        ...parsed,
        dailyGoals: { ...DEFAULT_STATE.dailyGoals, ...(parsed.dailyGoals || {}) },
        dailyLog: { ...DEFAULT_STATE.dailyLog, ...(parsed.dailyLog || {}) },
        stats: { ...DEFAULT_STATE.stats, ...(parsed.stats || {}) },
      };
      // Reset daily log counters if date rolled over
      if (merged.dailyLog.date !== todayIso()) {
        merged.dailyLog = {
          date: todayIso(),
          studyMinutes: 0,
          quizzesDone: 0,
          flashcardsReviewed: 0,
        };
      }
      return merged;
    } catch {
      return structuredClone(DEFAULT_STATE);
    }
  },

  save(state) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      // Ignore storage quota errors gracefully
    }
  },

  computeBadges(state) {
    const badges = [
      {
        id: "first_pdf",
        emoji: "📄",
        title: "Document Explorer",
        desc: "Upload your first PDF",
        unlocked: state.stats.pdfsUploaded >= 1,
      },
      {
        id: "first_quiz",
        emoji: "📝",
        title: "Exam Challenger",
        desc: "Complete at least 1 quiz",
        unlocked: state.quizHistory.length >= 1,
      },
      {
        id: "high_scorer",
        emoji: "🌟",
        title: "Honor Roll (80%+)",
        desc: "Score 80% or higher on a quiz",
        unlocked: state.quizHistory.some((q) => Number(q.percentage) >= 80),
      },
      {
        id: "bilingual_scholar",
        emoji: "🌐",
        title: "Bilingual Scholar",
        desc: "Use Bangla or Bangla–English mode",
        unlocked: state.stats.bilingualUsed >= 1,
      },
      {
        id: "focus_pomo",
        emoji: "⏱️",
        title: "Focus Sprinter",
        desc: "Log 25+ study minutes today",
        unlocked: state.dailyLog.studyMinutes >= 25,
      },
      {
        id: "tool_builder",
        emoji: "🧠",
        title: "Active Learner",
        desc: "Generate 3+ smart learning tools",
        unlocked: state.stats.toolsGenerated >= 3,
      },
    ];
    return badges;
  },
};
