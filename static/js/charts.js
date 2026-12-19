/**
 * Chart.js Analytics Renderer for Module 3 (Past Papers) and Module 6 (Dashboard).
 */
window.ScholarCharts = {
  instances: {},

  _destroy(key) {
    if (this.instances[key]) {
      this.instances[key].destroy();
      delete this.instances[key];
    }
  },

  _textColor() {
    return getComputedStyle(document.documentElement).getPropertyValue("--text").trim() || "#151b26";
  },

  renderDashboard(state) {
    if (typeof Chart === "undefined") return;
    const textColor = this._textColor();

    // 1. Subject-wise quiz scores
    const subjectBuckets = {};
    for (const q of state.quizHistory) {
      const subj = q.subject || "General";
      subjectBuckets[subj] = subjectBuckets[subj] || [];
      subjectBuckets[subj].push(Number(q.percentage || 0));
    }
    const subjLabels = Object.keys(subjectBuckets);
    const subjAvgs = subjLabels.map(
      (s) => +(subjectBuckets[s].reduce((a, b) => a + b, 0) / subjectBuckets[s].length).toFixed(1)
    );

    this._destroy("subjectScores");
    const ctx1 = document.getElementById("chart-subject-scores");
    if (ctx1) {
      this.instances.subjectScores = new Chart(ctx1, {
        type: "bar",
        data: {
          labels: subjLabels.length ? subjLabels : ["No quizzes yet"],
          datasets: [
            {
              label: "Avg Score %",
              data: subjAvgs.length ? subjAvgs : [0],
              backgroundColor: "#3b5bdb",
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, max: 100, ticks: { color: textColor } },
            x: { ticks: { color: textColor } },
          },
          plugins: { legend: { labels: { color: textColor } } },
        },
      });
    }

    // 2. Score trend line chart
    const recent = state.quizHistory.slice(-10);
    this._destroy("scoreTrend");
    const ctx2 = document.getElementById("chart-score-trend");
    if (ctx2) {
      this.instances.scoreTrend = new Chart(ctx2, {
        type: "line",
        data: {
          labels: recent.length ? recent.map((_, i) => `Quiz ${i + 1}`) : ["Start"],
          datasets: [
            {
              label: "Score %",
              data: recent.length ? recent.map((q) => Number(q.percentage || 0)) : [0],
              borderColor: "#1b9e5a",
              backgroundColor: "rgba(27, 158, 90, 0.15)",
              fill: true,
              tension: 0.3,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, max: 100, ticks: { color: textColor } },
            x: { ticks: { color: textColor } },
          },
          plugins: { legend: { labels: { color: textColor } } },
        },
      });
    }

    // 3. Syllabus coverage doughnut
    const items = state.syllabusItems || [];
    const avgCov = items.length
      ? Math.round(items.reduce((acc, it) => acc + Number(it.progress || 0), 0) / items.length)
      : 0;
    this._destroy("syllabus");
    const ctx3 = document.getElementById("chart-syllabus");
    if (ctx3) {
      this.instances.syllabus = new Chart(ctx3, {
        type: "doughnut",
        data: {
          labels: ["Completed %", "Remaining %"],
          datasets: [
            {
              data: [avgCov, Math.max(0, 100 - avgCov)],
              backgroundColor: ["#3b5bdb", "#cbd5e1"],
              borderWidth: 0,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: textColor } } },
        },
      });
    }
  },

  renderPastPaperChart(frequentTopics) {
    if (typeof Chart === "undefined") return;
    const textColor = this._textColor();
    this._destroy("pastPapers");
    const ctx = document.getElementById("chart-past-papers");
    if (!ctx) return;
    const top = (frequentTopics || []).slice(0, 7);
    this.instances.pastPapers = new Chart(ctx, {
      type: "bar",
      data: {
        labels: top.map((t) => t.topic),
        datasets: [
          {
            label: "Topic Frequency",
            data: top.map((t) => t.frequency),
            backgroundColor: "#7c3aed",
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { beginAtZero: true, ticks: { color: textColor, stepSize: 1 } },
          y: { ticks: { color: textColor } },
        },
        plugins: { legend: { labels: { color: textColor } } },
      },
    });
  },
};
