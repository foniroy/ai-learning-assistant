/**
 * Pomodoro / Study Timer Controller with Web Audio chime and Daily Goal logging.
 */
window.PomodoroTimer = {
  secondsLeft: 25 * 60,
  totalSeconds: 25 * 60,
  intervalId: null,
  onCompleteCallback: null,

  init(onMinuteLogged) {
    this.onCompleteCallback = onMinuteLogged;
    const modeSel = document.getElementById("pomo-mode-select");
    const toggleBtn = document.getElementById("pomo-toggle");
    const resetBtn = document.getElementById("pomo-reset");

    modeSel?.addEventListener("change", () => {
      this.stop();
      const mins = Number(modeSel.value || 25);
      this.totalSeconds = mins * 60;
      this.secondsLeft = this.totalSeconds;
      this.render();
    });

    toggleBtn?.addEventListener("click", () => {
      if (this.intervalId) {
        this.stop();
      } else {
        this.start();
      }
    });

    resetBtn?.addEventListener("click", () => {
      this.stop();
      const mins = Number(modeSel?.value || 25);
      this.totalSeconds = mins * 60;
      this.secondsLeft = this.totalSeconds;
      this.render();
    });

    this.render();
  },

  start() {
    if (this.intervalId) return;
    const toggleBtn = document.getElementById("pomo-toggle");
    if (toggleBtn) toggleBtn.textContent = "Pause";

    this.intervalId = setInterval(() => {
      this.secondsLeft -= 1;
      if (this.secondsLeft <= 0) {
        const completedMins = Math.max(1, Math.round(this.totalSeconds / 60));
        const modeVal = Number(document.getElementById("pomo-mode-select")?.value || 25);
        this.stop();
        this.secondsLeft = this.totalSeconds;
        this.playChime();
        // Only count study/focus presets (25 or 45 mins) toward study minutes
        if (modeVal >= 20 && typeof this.onCompleteCallback === "function") {
          this.onCompleteCallback(completedMins);
        }
      }
      this.render();
    }, 1000);
  },

  stop() {
    if (this.intervalId) {
      clearInterval(this.intervalId);
      this.intervalId = null;
    }
    const toggleBtn = document.getElementById("pomo-toggle");
    if (toggleBtn) toggleBtn.textContent = "Start";
  },

  render() {
    const mins = String(Math.floor(this.secondsLeft / 60)).padStart(2, "0");
    const secs = String(this.secondsLeft % 60).padStart(2, "0");
    const el = document.getElementById("pomo-display");
    if (el) el.textContent = `${mins}:${secs}`;
  },

  playChime() {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(660, ctx.currentTime);
      gain.gain.setValueAtTime(0.15, ctx.currentTime);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.45);
    } catch {
      // AudioContext unavailable in headless/restricted contexts
    }
  },
};
