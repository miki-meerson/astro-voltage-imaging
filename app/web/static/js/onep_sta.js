// The STA tab of a 1P experiment: the stim-triggered average movies of a group of stims, made with and without the background regressed out, side by side on one colour scale, with the time course
// of both and the background. Data: app/services/onep_sta.py (what the 1P STA step saved).
(function () {
  const ID = JSON.parse(document.getElementById("page-data").textContent).onepId;
  const $ = id => document.getElementById(id);
  const {setup, format: fmt} = PlotCanvas;
  const pre = $("sta-pre");  // the windows of the table follow the time before a stim
  if (pre) pre.addEventListener("change", () => { location.search = `?pre=${encodeURIComponent(pre.value)}`; });
  if (!$("sta-group")) return;  // no result yet

  const SCALE = [[5, 48, 97], [67, 147, 195], [247, 247, 247], [214, 96, 77], [103, 0, 31]];  // blue (negative) to red (positive)
  const color = x => {
    const p = (Math.max(-1, Math.min(1, x)) + 1) / 2 * (SCALE.length - 1), i = Math.min(SCALE.length - 2, Math.floor(p)), f = p - i;
    return SCALE[i].map((c, k) => Math.round(c + (SCALE[i + 1][k] - c) * f));
  };
  const LUT = Array.from({length: 255}, (_, i) => color((i - 127) / 127));  // a signed byte v is LUT[v + 127]
  const GRID = "#1c2630", TEXT = "#9aa8b7", PB = "#e7edf4", REG = "#ff6b6b", STIM = "rgba(79, 163, 255, 0.18)";
  let D = null, movies = null, frame = 0, timer = null;

  // dF/F of a 1P response is a fraction of a percent: the values are written in percent, with as many decimals as the spacing of the ticks needs (never "0.00" for a real signal)
  const decimals = ticks => ticks.length < 2 ? 2 : Math.max(0, Math.ceil(-Math.log10(Math.abs(ticks[1] - ticks[0])) - 1e-9));
  const percent = v => `${(v * 100).toPrecision(2)}%`;

  const signedBytes = b64 => { const bin = atob(b64), out = new Int8Array(bin.length); for (let i = 0; i < bin.length; i++) out[i] = (bin.charCodeAt(i) << 24) >> 24; return out; };

  function paint(canvas, data, f) {
    const {width, height} = D, size = width * height, ctx = canvas.getContext("2d"), image = ctx.createImageData(width, height);
    for (let i = 0; i < size; i++) { const c = LUT[data[f * size + i] + 127]; image.data[4 * i] = c[0]; image.data[4 * i + 1] = c[1]; image.data[4 * i + 2] = c[2]; image.data[4 * i + 3] = 255; }
    ctx.putImageData(image, 0, 0);
  }

  function drawBar() {
    const [ctx, W, H] = setup($("sta-bar")), L = 6, w = W - 2 * L;
    for (let x = 0; x < w; x++) { ctx.fillStyle = `rgb(${color(2 * x / (w - 1) - 1)})`; ctx.fillRect(L + x, 2, 1, 8); }
    ctx.font = "10px sans-serif"; ctx.fillStyle = TEXT; ctx.textBaseline = "top"; ctx.textAlign = "left"; ctx.fillText(percent(-D.lim), L, 12);
    ctx.textAlign = "center"; ctx.fillText("dF/F", W / 2, 12); ctx.textAlign = "right"; ctx.fillText(percent(D.lim), W - L, 12);
  }

  // the mean dF/F over the tissue of both averages, the stim shaded and the frame that is shown marked
  function drawCourse() {
    const [ctx, W, H] = setup($("sta-course")), L = 56, R = 12, T = 12, B = 34, t = D.t, all = [...D.course_pb, ...D.course_reg];
    const lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.1 || 0.001, X = v => L + (v - t[0]) / (t[t.length - 1] - t[0]) * (W - L - R), Y = v => T + (1 - (v - lo + pad) / (hi - lo + 2 * pad)) * (H - T - B);
    ctx.fillStyle = STIM; ctx.fillRect(X(0), T, Math.max(1, X(D.duration_ms / 1000) - X(0)), H - T - B);
    ctx.font = "11px sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const yTicks = TimeAxis.nice((lo - pad) * 100, (hi + pad) * 100, 5), places = decimals(yTicks);  // in percent
    yTicks.forEach(p => { const v = p / 100; ctx.strokeStyle = p === 0 ? "#3b4a5b" : GRID; ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke(); ctx.fillStyle = TEXT; ctx.fillText(p.toFixed(places), L - 6, Y(v)); });
    ctx.save(); ctx.translate(12, T + (H - T - B) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillStyle = TEXT; ctx.fillText("dF/F (%)", 0, 0); ctx.restore();
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    TimeAxis.nice(t[0], t[t.length - 1], 8).forEach(v => { ctx.fillStyle = TEXT; ctx.fillText(fmt(v), X(v), H - B + 4); });
    ctx.fillText("seconds from the stim", L + (W - L - R) / 2, H - 16);
    [[D.course_pb, PB, "photobleaching corrected"], [D.course_reg, REG, "background regressed out"]].forEach(([values, c, label], k) => {
      ctx.strokeStyle = c; ctx.lineWidth = 1.6; ctx.beginPath(); values.forEach((v, i) => i ? ctx.lineTo(X(t[i]), Y(v)) : ctx.moveTo(X(t[i]), Y(v))); ctx.stroke(); ctx.lineWidth = 1;
      ctx.fillStyle = c; ctx.textAlign = "left"; ctx.fillText(label, L + 8, T + 4 + 14 * k);
    });
    ctx.strokeStyle = "#f2c14e"; ctx.beginPath(); ctx.moveTo(X(t[frame]), T); ctx.lineTo(X(t[frame]), H - B); ctx.stroke();
  }

  function show(f) {
    frame = f;
    paint($("sta-pb"), movies.pb, f); paint($("sta-reg"), movies.reg, f);
    $("sta-scrub").value = f;
    const t = D.t[f];
    $("sta-readout").textContent = `t = ${t >= 0 ? "+" : ""}${t.toFixed(2)} s${t >= 0 && t < D.duration_ms / 1000 ? "  [STIM]" : ""}`;
    drawCourse();
  }

  function stop() { clearInterval(timer); timer = null; $("sta-play").textContent = "Play"; }

  async function loadGroup() {
    stop();
    try {
      const res = await fetch(`/onep/${ID}/sta/group/${$("sta-group").value}.json`), body = await res.json();
      if (!res.ok) throw new Error(body.message || `Request failed (${res.status})`);
      D = body; movies = {pb: signedBytes(D.pb), reg: signedBytes(D.reg)};
      for (const id of ["sta-pb", "sta-reg"]) { $(id).width = D.width; $(id).height = D.height; }
      $("sta-scrub").max = D.frames - 1;
      drawBar();
      show(Math.max(0, D.t.findIndex(v => v >= 0)));  // open on the first frame after the stim starts
    } catch (error) { $("sta-summary").textContent = error.message; }
  }

  $("sta-group").addEventListener("change", loadGroup);
  $("sta-scrub").addEventListener("input", () => { stop(); show(Number($("sta-scrub").value)); });
  $("sta-play").addEventListener("click", () => {
    if (!D) return;
    if (timer) { stop(); return; }
    $("sta-play").textContent = "Pause";
    timer = setInterval(() => show((frame + 1) % D.frames), 80);
  });
  window.addEventListener("resize", () => { if (D) { drawBar(); drawCourse(); } });

  // the background: the mean image with the pixels the background is the mean of, and its trace next to the mean of the whole frame before and after it is regressed out
  async function loadBackground() {
    try {
      const res = await fetch(`/onep/${ID}/sta/background.json`), B = await res.json();
      if (!res.ok) throw new Error(B.message || `Request failed (${res.status})`);
      $("sta-bg-summary").textContent = `The darkest ${B.percent}% of the pixels (${B.n_pixels}, in orange) give the background; the slope of a pixel on it is ${B.beta_mean.toFixed(2)} on average (spread ${B.beta_std.toFixed(2)}).`;
      const canvas = $("sta-bg-image"), ctx = canvas.getContext("2d"), image = ctx.createImageData(B.width, B.height), gray = signedBytes(B.mean_image), mask = signedBytes(B.mask);
      canvas.width = B.width; canvas.height = B.height;
      for (let i = 0; i < B.width * B.height; i++) {
        const v = gray[i] & 255, on = mask[i] > 0;
        image.data[4 * i] = on ? 0.45 * v + 140 : v; image.data[4 * i + 1] = on ? 0.45 * v + 70 : v; image.data[4 * i + 2] = on ? 0.45 * v : v; image.data[4 * i + 3] = 255;
      }
      ctx.putImageData(image, 0, 0);
      const details = $("sta-background").querySelector("details"), redraw = () => { if (details.open) drawTraces(B); };  // a closed section has no width to draw in
      details.addEventListener("toggle", redraw);
      window.addEventListener("resize", redraw);
    } catch (error) { $("sta-bg-summary").textContent = error.message; }
  }

  function drawTraces(B) {
    const [ctx, W, H] = setup($("sta-bg-trace")), L = 56, R = 12, T = 12, Bm = 34, series = [[B.mean_before, PB, "mean of the frame"], [B.mean_after, REG, "mean of the frame, background regressed out"], [B.background, "#f2a65a", "background"]];
    const centered = series.map(([values, c, label]) => { const mean = values.reduce((u, v) => u + v, 0) / values.length; return [values.map(v => v - mean), c, label]; });
    const all = centered.flatMap(s => s[0]), lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.1 || 1, t0 = B.time[0], t1 = B.time[B.time.length - 1];
    const X = v => L + (v - t0) / (t1 - t0) * (W - L - R), Y = v => T + (1 - (v - lo + pad) / (hi - lo + 2 * pad)) * (H - T - Bm);
    ctx.font = "11px sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const yTicks = TimeAxis.nice(lo - pad, hi + pad, 5), places = decimals(yTicks);
    yTicks.forEach(v => { ctx.strokeStyle = v === 0 ? "#3b4a5b" : GRID; ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke(); ctx.fillStyle = TEXT; ctx.fillText(v.toFixed(places), L - 6, Y(v)); });
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    TimeAxis.nice(t0, t1, 8).forEach(v => { ctx.fillStyle = TEXT; ctx.fillText(fmt(v), X(v), H - Bm + 4); });
    ctx.fillText("seconds (change from the mean of each trace)", L + (W - L - R) / 2, H - 16);
    centered.forEach(([values, c, label], k) => {
      ctx.strokeStyle = c; ctx.beginPath(); values.forEach((v, i) => i ? ctx.lineTo(X(B.time[i]), Y(v)) : ctx.moveTo(X(B.time[i]), Y(v))); ctx.stroke();
      ctx.fillStyle = c; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText(label, L + 8, T + 4 + 14 * k);
    });
  }

  loadGroup();
  loadBackground();
})();
