// The page of a 1P experiment: the laser waveform with the intensity of the movie on one time axis (data: app/services/onep.py `laser_plot`, every frame), and the logs of the preprocessing steps.
// The plot zooms and pans in time (PlotView). The laser can be moved by hand, a whole frame at a time (slider, arrows, the keys); Apply reruns the laser sync with that offset.
(function () {
  const ID = JSON.parse(document.getElementById("page-data").textContent).onepId;
  const $ = id => document.getElementById(id);
  const {setup, format: fmt} = PlotCanvas;
  const L = 60, R = 14, T = 10, B = 34, GAP = 12, TEXT = "#9aa8b7", MOVIE = "#7bd88f", DIGITAL = "#ff9f43", ANALOG = "#4fa3ff", BAND = "rgba(79, 163, 255, 0.14)";
  const MAX_SHIFT_SECONDS = 10;  // how far the slider moves the laser either way
  const canvas = $("laser-plot");

  let shown = null;  // the data of the plot that is drawn now (the whole movie, or the trimmed one)
  let shift = 0;     // frames the laser is moved from the saved alignment (later is positive)
  let view = null;   // the zoom of the time axis, shared with the zoom and pan of the canvas

  const first = (times, t) => { let lo = 0, hi = times.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (times[mid] < t) lo = mid + 1; else hi = mid; } return lo; };  // first index at or after t
  const moved = (values, i) => i - shift >= 0 && i - shift < values.length ? values[i - shift] : 0;  // the laser value of frame i with the laser moved

  // a signal that is constant within each frame, drawn as steps over frames i0..i1 (value(i) in 0..1 -> Y)
  function steps(ctx, times, i0, i1, value, X, Y, color) {
    ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.beginPath();
    for (let i = i0; i <= i1; i++) {
      const x0 = X(times[i]), x1 = X(i + 1 < times.length ? times[i + 1] : times[i] + 1 / shown.fps), y = Y(value(i));
      i === i0 ? ctx.moveTo(x0, y) : ctx.lineTo(x0, y);
      ctx.lineTo(x1, y);
    }
    ctx.stroke(); ctx.lineWidth = 1;
  }

  // two plots under each other on one time axis: the movie's mean intensity above, the laser (digital as it is, analog scaled to its largest value) below; the laser epochs are shaded in both
  function draw() {
    const D = shown, [ctx, W, H] = setup(canvas), plotH = (H - T - B - GAP) / 2, [x0, x1] = view.x, X = t => L + (t - x0) / (x1 - x0) * (W - L - R);
    const tops = [T, T + plotH + GAP], times = D.frame_time, i0 = Math.max(0, first(times, x0) - 1), i1 = Math.min(times.length - 1, first(times, x1));
    ctx.font = "11px sans-serif";
    tops.forEach(top => { ctx.strokeStyle = "#3b4a5b"; ctx.strokeRect(L, top, W - L - R, plotH); });
    ctx.save(); ctx.beginPath(); ctx.rect(L, T, W - L - R, H - T - B); ctx.clip();
    ctx.fillStyle = BAND;
    for (let i = i0, start = null; i <= i1 + 1; i++) {  // the frames where the laser is on, as bands over both plots
      const on = i <= i1 && moved(D.frame_digital, i) > 0;
      if (on && start === null) start = i;
      if (!on && start !== null) {
        const xa = X(times[start]), xb = X(times[Math.min(i, times.length - 1)]);
        tops.forEach(top => ctx.fillRect(xa, top, Math.max(1, xb - xa), plotH));
        start = null;
      }
    }
    ctx.restore();
    if (D.movie_mean.length) {
      const m0 = first(D.movie_time, x0), m1 = Math.min(D.movie_mean.length - 1, first(D.movie_time, x1));
      let lo = Infinity, hi = -Infinity;
      for (let i = m0; i <= m1; i++) { const v = D.movie_mean[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
      if (!(lo < hi)) { lo = 0; hi = 1; }
      const pad = (hi - lo) * 0.08, Y = v => tops[0] + (1 - (v - lo + pad) / (hi - lo + 2 * pad)) * plotH;
      ctx.save(); ctx.beginPath(); ctx.rect(L, tops[0], W - L - R, plotH); ctx.clip();
      ctx.strokeStyle = MOVIE; ctx.lineWidth = 1.2; ctx.beginPath();
      for (let i = m0; i <= m1; i++) i === m0 ? ctx.moveTo(X(D.movie_time[i]), Y(D.movie_mean[i])) : ctx.lineTo(X(D.movie_time[i]), Y(D.movie_mean[i]));
      ctx.stroke(); ctx.lineWidth = 1; ctx.restore();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      TimeAxis.nice(lo, hi, 4).forEach(v => { ctx.fillStyle = TEXT; ctx.fillText(fmt(v), L - 6, Y(v)); });
    }
    ctx.fillStyle = MOVIE; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText("movie mean intensity", L + 6, tops[0] + 4);
    const Y2 = v => tops[1] + (1 - v) * plotH * 0.9 - plotH * 0.05, analogTop = D.frame_analog.length ? Math.max(...D.frame_analog.map(Math.abs)) || 1 : 1;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    [0, 1].forEach(v => { ctx.fillStyle = TEXT; ctx.fillText(String(v), L - 6, Y2(v)); });
    ctx.save(); ctx.beginPath(); ctx.rect(L, tops[1], W - L - R, plotH); ctx.clip();
    steps(ctx, times, i0, i1, i => Math.min(1, moved(D.frame_digital, i)), X, Y2, DIGITAL);
    if (D.frame_analog.length) steps(ctx, times, i0, i1, i => moved(D.frame_analog, i) / analogTop, X, Y2, ANALOG);
    ctx.restore();
    ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillStyle = DIGITAL; ctx.fillText("digital laser", L + 6, tops[1] + 4);
    if (D.frame_analog.length) { ctx.fillStyle = ANALOG; ctx.textAlign = "right"; ctx.fillText(`analog laser (scaled to its largest value, ${fmt(analogTop)})`, W - R - 6, tops[1] + 4); }
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillStyle = TEXT;
    TimeAxis.nice(x0, x1, 8).forEach(v => ctx.fillText(fmt(v), X(v), H - B + 4));
    ctx.fillText("seconds from the first movie frame", L + (W - L - R) / 2, H - 16);
  }

  const frameSeconds = () => 1 / shown.fps;
  const offsetSeconds = () => Math.round(((shown.summary.laser_offset_seconds || 0) + shift * frameSeconds()) * 1e6) / 1e6;  // from the trigger alignment, as the sync step takes it

  function showShift() {
    const sign = shift > 0 ? "+" : "";
    $("laser-shift-text").textContent = `${sign}${shift} frames (${sign}${(shift * frameSeconds()).toFixed(3)} s), offset ${offsetSeconds().toFixed(3)} s`;
    $("laser-shift").value = shift;
    $("laser-apply").disabled = shift === 0;
  }
  function setShift(frames) {
    const limit = Math.round(MAX_SHIFT_SECONDS * shown.fps);
    shift = Math.max(-limit, Math.min(limit, Math.round(frames)));
    if ($("laser-align")) showShift();
    draw();
  }

  async function loadLaser(trimmed) {
    try {
      const res = await fetch(`/onep/${ID}/laser.json?frames=1${trimmed ? "&trimmed=1" : ""}`), D = await res.json();
      if (!res.ok) throw new Error(D.message || `Request failed (${res.status})`);
      const s = D.summary, seconds = s.epoch_seconds.length ? `${s.n_laser_epochs} laser epochs of ${s.epoch_seconds.map(v => (+v).toFixed(2)).filter((v, i, a) => a.indexOf(v) === i).join(" / ")} s` : "no laser epoch";
      $("laser-summary").textContent = `${seconds}, ${s.laser_source}${s.laser_offset_seconds ? `, moved ${s.laser_offset_seconds > 0 ? "+" : ""}${s.laser_offset_seconds} s by hand` : ""}, frames placed by ${s.alignment_source}.${D.warning ? " " + D.warning : ""}`;
      shown = D; shift = 0;
      if (!view) {  // one view for the canvas: the zoom and pan are wired to it once
        view = PlotView.create({x: [0, D.seconds], y: [0, 1]}, draw);  // only the time zooms; each plot fits its own height
        PlotView.attach(view, canvas, () => ({L, R, T, B}));
      }
      view.base = {x: [0, D.seconds], y: [0, 1]}; view.x = [0, D.seconds];
      const align = $("laser-align");
      if (align) {  // the laser is moved on the whole movie: the trimmed laser is made from it
        align.hidden = trimmed;
        const limit = Math.round(MAX_SHIFT_SECONDS * D.fps);
        $("laser-shift").min = -limit; $("laser-shift").max = limit;
        showShift();
      }
      draw();
    } catch (error) { $("laser-summary").textContent = error.message; }
  }
  window.addEventListener("resize", () => { if (shown) draw(); });
  const choose = $("laser-view");  // there when the movie has been trimmed: switch between the whole movie and the trimmed one
  if (choose) choose.addEventListener("change", () => loadLaser(choose.value === "1"));

  if ($("laser-align")) {
    $("laser-shift").addEventListener("input", e => setShift(Number(e.target.value)));
    document.querySelectorAll("[data-nudge]").forEach(button => button.addEventListener("click", () => setShift(shift + Number(button.dataset.nudge))));
    $("laser-reset").addEventListener("click", () => setShift(0));
    canvas.addEventListener("keydown", e => {  // the arrow keys over the plot: a frame, with Shift ten
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      setShift(shift + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1));
    });
    $("laser-apply").addEventListener("click", async () => {
      const seconds = offsetSeconds();
      if (!confirm(`Rerun the laser sync with the laser ${seconds.toFixed(3)} s from the trigger alignment? The trimmed laser waveform, if there is one, is deleted. The STA and ROI runs are not changed: run them again afterwards.`)) return;
      $("laser-apply").disabled = true;
      try {
        const res = await fetch(`/onep/${ID}/run`, {method: "POST", headers: {"Content-Type": "application/x-www-form-urlencoded"}, body: new URLSearchParams({step: "laser_sync", laser_offset_seconds: String(seconds), laser_choice: shown.summary.laser_choice || "auto"})});
        if (!res.ok) throw new Error(`The laser sync was not started (${res.status}). See the page of the experiment.`);
        location.href = `/onep/${ID}`;
      } catch (error) {
        $("laser-summary").textContent = error.message;
        showShift();
      }
    });
  }

  document.querySelectorAll("[data-step-log]").forEach(button => button.addEventListener("click", async () => {
    const box = document.querySelector(`[data-log-for="${button.dataset.stepLog}"]`);
    if (!box.hidden) { box.hidden = true; button.textContent = "Show log"; return; }
    try {
      const res = await fetch(`/onep/${ID}/steps/${button.dataset.stepLog}/log.json`), body = await res.json();
      box.textContent = res.ok ? body.text : body.message;
    } catch (error) { box.textContent = error.message; }
    box.hidden = false; button.textContent = "Hide log";
  }));
  loadLaser(choose ? choose.value === "1" : false);
})();
