// The ROIs tab of a 1P experiment: the PCA / ICA ROIs of one group of stims on the mean image, the mean dF/F of each, and the test of the group against random sets of background pixels.
// Data: app/services/onep_rois.py (what the 1P ROI step saved).
(function () {
  const PAGE = JSON.parse(document.getElementById("page-data").textContent);
  const $ = id => document.getElementById(id);
  if (!$("roi-group")) return;  // no result yet
  const {setup, format: fmt} = PlotCanvas;
  const GRID = "#1c2630", TEXT = "#9aa8b7", STIM = "rgba(79, 163, 255, 0.18)", EDGE = "#f2c14e";
  const PALETTE = ["#4fa3ff", "#ff6b6b", "#37c6a6", "#f2a65a", "#c792ea", "#e7d85a", "#5ad1e7", "#ff8fb1", "#9bd16a", "#b3a1ff"];
  const SPOT = [0, 229, 255], MEAN_ALPHA = 0.85;  // the bold mean over single traces
  const color = k => PALETTE[k % PALETTE.length];
  let D = null, selected = -1, spots = null, order = {key: "roi", down: false};  // order: the column the table is sorted by  // spots: the blue SLM mask of the movie rectangle, once asked for

  const bytes = b64 => { const bin = atob(b64), out = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i); return out; };
  const percent = v => `${(v * 100).toPrecision(2)}%`;
  const decimals = ticks => ticks.length < 2 ? 2 : Math.max(0, Math.ceil(-Math.log10(Math.abs(ticks[1] - ticks[0])) - 1e-9));
  const pText = p => p < 0.001 ? "< 0.001" : p.toFixed(3);

  // the mean image, each ROI outlined in its colour and numbered at its centre; the selected ROI has a white outline inside a ring of its colour, the others are dimmed
  function drawMap() {
    const canvas = $("roi-map"), {width, height} = D, ctx = canvas.getContext("2d"), image = ctx.createImageData(width, height), gray = bytes(D.mean_image), labels = bytes(D.labels), pick = selected + 1;
    canvas.width = width; canvas.height = height;
    const centre = D.traces.map(() => [0, 0, 0]), at = (x, y) => x < 0 || y < 0 || x >= width || y >= height ? 0 : labels[y * width + x];
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const i = y * width + x, k = labels[i], v = gray[i];
      let rgb = [v, v, v];
      if (k) {
        centre[k - 1][0] += x; centre[k - 1][1] += y; centre[k - 1][2]++;
        const edge = [at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1)].some(n => n !== k), c = hex(color(k - 1)), dim = pick && k !== pick ? 0.45 : 1;
        if (k === pick) rgb = edge ? [255, 255, 255] : rgb.map((u, m) => 0.65 * u + 0.35 * c[m]);
        else rgb = edge ? c.map(u => u * dim + v * (1 - dim)) : rgb.map((u, m) => 0.88 * u + 0.12 * c[m]);
      } else if (pick && [at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1)].includes(pick)) rgb = hex(color(pick - 1));
      if (spots && $("roi-spots").checked && spots.mask[i]) rgb = rgb.map((u, m) => 0.55 * u + 0.45 * SPOT[m]);  // the spots tint the pixels under them, the outlines stay readable
      [image.data[4 * i], image.data[4 * i + 1], image.data[4 * i + 2], image.data[4 * i + 3]] = [...rgb, 255];
    }
    ctx.putImageData(image, 0, 0);
    ctx.font = `${Math.max(8, Math.round(height / 14))}px sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    centre.forEach((c, k) => { if (c[2]) { ctx.fillStyle = pick && k + 1 !== pick ? "rgba(255,255,255,0.5)" : "#fff"; ctx.fillText(String(k + 1), c[0] / c[2], c[1] / c[2]); } });
  }

  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));

  // the mean dF/F of the ROIs against the time from the stim, the stim shaded; the selected ROI is drawn on top, thicker
  function drawTraces() {
    const [ctx, W, H] = setup($("roi-traces")), L = 52, R = 10, T = 10, B = 34, t = D.t, all = D.traces.flat(), lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.08 || 0.001;
    const X = v => L + (v - t[0]) / (t[t.length - 1] - t[0]) * (W - L - R), Y = v => T + (1 - (v - lo + pad) / (hi - lo + 2 * pad)) * (H - T - B);
    ctx.fillStyle = STIM; ctx.fillRect(X(0), T, Math.max(1, X(D.duration_ms / 1000) - X(0)), H - T - B);
    ctx.font = "11px sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const yTicks = TimeAxis.nice((lo - pad) * 100, (hi + pad) * 100, 5), places = decimals(yTicks);
    yTicks.forEach(p => { const v = p / 100; ctx.strokeStyle = p === 0 ? "#3b4a5b" : GRID; ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke(); ctx.fillStyle = TEXT; ctx.fillText(p.toFixed(places), L - 6, Y(v)); });
    ctx.save(); ctx.translate(11, T + (H - T - B) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillStyle = TEXT; ctx.fillText("dF/F (%)", 0, 0); ctx.restore();
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    TimeAxis.nice(t[0], t[t.length - 1], 6).forEach(v => { ctx.fillStyle = TEXT; ctx.fillText(fmt(v), X(v), H - B + 4); });
    ctx.fillText("seconds from the stim", L + (W - L - R) / 2, H - 16);
    const order = D.traces.map((_, k) => k).sort((a, b) => (a === selected) - (b === selected));
    order.forEach(k => {
      ctx.strokeStyle = color(k); ctx.globalAlpha = selected < 0 || k === selected ? 1 : 0.25; ctx.lineWidth = k === selected ? 2.4 : 1.2;
      ctx.beginPath(); D.traces[k].forEach((v, i) => i ? ctx.lineTo(X(t[i]), Y(v)) : ctx.moveTo(X(t[i]), Y(v))); ctx.stroke();
    });
    const mean = t.map((_, i) => D.traces.reduce((u, v) => u + v[i], 0) / D.traces.length);  // the mean of all ROIs, bold and a little transparent over the single traces
    ctx.globalAlpha = MEAN_ALPHA; ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 3; ctx.beginPath(); mean.forEach((v, i) => i ? ctx.lineTo(X(t[i]), Y(v)) : ctx.moveTo(X(t[i]), Y(v))); ctx.stroke();
    ctx.globalAlpha = 1; ctx.lineWidth = 1;
  }

  // how large the mean effect of the ROIs is against that of random sets of background pixels of the same sizes
  function drawHist() {
    const [ctx, W, H] = setup($("roi-hist")), L = 44, R = 10, T = 22, B = 34, {edges, counts} = D.histogram, top = Math.max(...counts);
    const lo = Math.min(edges[0], D.group_effect), hi = Math.max(edges[edges.length - 1], D.group_effect), span = (hi - lo) * 1.06 || 1;
    const X = v => L + (v - lo) / span * (W - L - R), Y = c => T + (1 - c / top) * (H - T - B);
    ctx.fillStyle = "#4a5a6c";
    counts.forEach((c, i) => ctx.fillRect(X(edges[i]), Y(c), Math.max(1, X(edges[i + 1]) - X(edges[i]) - 1), H - B - Y(c)));
    ctx.strokeStyle = D.p_group < D.significance ? "#ff6b6b" : EDGE; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(D.group_effect), T - 4); ctx.lineTo(X(D.group_effect), H - B); ctx.stroke(); ctx.lineWidth = 1;
    ctx.font = "11px sans-serif"; ctx.fillStyle = TEXT; ctx.textBaseline = "top";
    ctx.textAlign = D.group_effect > lo + span / 2 ? "right" : "left"; ctx.fillText(`ROIs ${percent(D.group_effect)}, p = ${pText(D.p_group)}`, X(D.group_effect) + (D.group_effect > lo + span / 2 ? -5 : 5), 2);
    const ticks = TimeAxis.nice(lo * 100, (lo + span) * 100, 5), places = decimals(ticks);
    ctx.textAlign = "center";
    ticks.forEach(p => ctx.fillText(p.toFixed(places), X(p / 100), H - B + 4));
    ctx.fillText("mean effect of random sets (%)", L + (W - L - R) / 2, H - 16);
    ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(L, H - B); ctx.lineTo(W - R, H - B); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(String(top), L - 5, T); ctx.fillText("0", L - 5, H - B);
  }

  // the rows in the order of the sorted column (the ROI number breaks ties); a ROI keeps its number and its colour wherever it is in the table
  function fillTable() {
    const value = k => order.key === "roi" ? k : D[order.key][k], rows = D.p.map((_, k) => k).sort((a, b) => (value(a) - value(b)) * (order.down ? -1 : 1) || a - b);
    document.querySelectorAll("#roi-result th[data-sort]").forEach(th => th.classList.toggle("sorted", th.dataset.sort === order.key));
    document.querySelectorAll("#roi-result th[data-sort]").forEach(th => th.dataset.dir = th.dataset.sort === order.key ? (order.down ? "down" : "up") : "");
    $("roi-rows").innerHTML = rows.map(k => [D.p[k], k]).map(([p, k]) => `<tr data-roi="${k}" class="${p < D.significance ? "roi-sig" : ""}"><td><span class="roi-dot" style="background:${color(k)}"></span>${k + 1}</td><td>${D.area[k]}</td><td>${percent(D.effect[k])}</td><td>${percent(D.null_p95[k])}</td><td>${pText(p)}</td></tr>`).join("");
    $("roi-rows").querySelectorAll("tr").forEach(row => row.addEventListener("click", () => { const k = Number(row.dataset.roi); selected = selected === k ? -1 : k; refresh(); }));
    refreshRows();
  }

  document.querySelectorAll("#roi-result th[data-sort]").forEach(th => th.addEventListener("click", () => {
    order = {key: th.dataset.sort, down: order.key === th.dataset.sort ? !order.down : false};  // the same column again reverses the order
    if (D) fillTable();
  }));

  const refreshRows = () => $("roi-rows").querySelectorAll("tr").forEach(row => row.classList.toggle("selected", Number(row.dataset.roi) === selected));

  // the mean of the whole corrected movie over the chosen ROI with the laser waveforms on the same axes: the epochs of the digital laser shaded, the analog laser as a line on its own scale at the right
  const MOVIE = "#7bd88f", ANALOG = "#4fa3ff", BAND = "rgba(255, 159, 67, 0.16)", moviePlots = {};
  function drawMovie(M) {
    const [ctx, W, H] = setup($("roi-movie")), L = 64, R = 56, T = 12, B = 34, X = v => L + v / M.seconds * (W - L - R);
    const lo = Math.min(...M.trace), hi = Math.max(...M.trace), pad = (hi - lo) * 0.08 || 1, Y = v => T + (1 - (v - lo + pad) / (hi - lo + 2 * pad)) * (H - T - B);
    ctx.fillStyle = BAND; M.epochs.forEach(([a, b]) => ctx.fillRect(X(a), T, Math.max(1, X(b) - X(a)), H - T - B));
    ctx.strokeStyle = "#3b4a5b"; ctx.strokeRect(L, T, W - L - R, H - T - B);
    ctx.font = "11px sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    TimeAxis.nice(lo, hi, 5).forEach(v => { ctx.fillStyle = TEXT; ctx.fillText(fmt(v), L - 6, Y(v)); });
    let top = 0;
    if (M.analog.length) {
      top = Math.max(...M.analog.map(Math.abs)) || 1;
      const Y2 = v => T + (1 - v / top) * (H - T - B);
      ctx.textAlign = "left"; TimeAxis.nice(0, top, 4).forEach(v => { ctx.fillStyle = ANALOG; ctx.fillText(fmt(v), W - R + 6, Y2(v)); });
      ctx.strokeStyle = ANALOG; ctx.lineWidth = 1.2; ctx.beginPath(); M.laser_time.forEach((t, i) => i ? ctx.lineTo(X(t), Y2(Math.max(0, M.analog[i]))) : ctx.moveTo(X(t), Y2(Math.max(0, M.analog[i])))); ctx.stroke();
    }
    ctx.strokeStyle = MOVIE; ctx.lineWidth = 1.2; ctx.beginPath(); M.time.forEach((t, i) => i ? ctx.lineTo(X(t), Y(M.trace[i])) : ctx.moveTo(X(t), Y(M.trace[i]))); ctx.stroke(); ctx.lineWidth = 1;
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillStyle = TEXT;
    TimeAxis.nice(0, M.seconds, 8).forEach(v => ctx.fillText(fmt(v), X(v), H - B + 4));
    ctx.fillText("seconds from the first movie frame", L + (W - L - R) / 2, H - 16);
    ctx.save(); ctx.translate(12, T + (H - T - B) / 2); ctx.rotate(-Math.PI / 2); ctx.fillStyle = MOVIE; ctx.fillText(`ROI ${M.roi} mean intensity`, 0, 0); ctx.restore();
    if (M.analog.length) { ctx.save(); ctx.translate(W - 10, T + (H - T - B) / 2); ctx.rotate(Math.PI / 2); ctx.fillStyle = ANALOG; ctx.fillText("analog laser", 0, 0); ctx.restore(); }
  }

  async function showMovie() {
    if (!PAGE.tracesReady) return;
    if (selected < 0) { $("roi-movie-note").textContent = "Pick a ROI in the table."; $("roi-movie").hidden = true; return; }
    const key = `${$("roi-group").value}/${selected + 1}`;
    try {
      if (!moviePlots[key]) {
        const res = await fetch(`/onep/${PAGE.onepId}/rois/trace/${key}.json`), body = await res.json();
        if (!res.ok) throw new Error(body.message || `Request failed (${res.status})`);
        moviePlots[key] = body;
      }
      if (`${$("roi-group").value}/${selected + 1}` !== key) return;  // another ROI was picked while this one loaded
      $("roi-movie-note").textContent = `ROI ${selected + 1} of group ${$("roi-group").value}, run ${moviePlots[key].run_id}. Shaded: digital laser on; blue line: analog laser.`;
      $("roi-movie").hidden = false;
      drawMovie(moviePlots[key]);
    } catch (error) { $("roi-movie").hidden = true; $("roi-movie-note").textContent = error.message; }
  }

  function refresh() {
    drawMap(); drawTraces(); refreshRows(); showMovie();
  }

  async function load() {
    try {
      const res = await fetch(`/onep/${PAGE.onepId}/rois/group/${$("roi-group").value}.json`), body = await res.json();
      if (!res.ok) throw new Error(body.message || `Request failed (${res.status})`);
      D = body; selected = -1;
      const sig = D.p.filter(p => p < D.significance).length;
      $("roi-summary").textContent = `${D.duration_ms} ms stims, ${D.n_used} averaged: ${D.traces.length} ROIs, ${sig} with p < ${D.significance} (${(D.significance * D.traces.length).toFixed(1)} expected by chance), group p = ${pText(D.p_group)}. Brightness vs effect: rho ${D.f0_rho === null ? "n/a" : D.f0_rho.toFixed(2)}; trace vs tissue response: r ${D.kinetic_r === null ? "n/a" : D.kinetic_r.toFixed(2)}.`;
      fillTable(); refresh(); drawHist(); loadReliable();
    } catch (error) { $("roi-summary").textContent = error.message; }
  }

  // the spots are those of the SLM tab (its threshold slider and shift, kept in the browser)
  async function toggleSpots() {
    if ($("roi-spots").checked) {  // asked for every time the box is ticked: the threshold is the one the SLM tab has now
      let saved = {};
      try { saved = JSON.parse(localStorage.getItem(`slm-${PAGE.onepId}`)) || {}; } catch (error) { saved = {}; }
      try {
        const res = await fetch(`/onep/${PAGE.onepId}/slm/spots.json?percent=${saved.percent ?? 99.5}&dx=${saved.dx ?? 0}&dy=${saved.dy ?? 0}`), body = await res.json();
        if (!res.ok) throw new Error(body.message || `Request failed (${res.status})`);
        if (body.width !== D.width || body.height !== D.height) throw new Error(`The movie rectangle is ${body.width} x ${body.height} px but the ROI map is ${D.width} x ${D.height} px.`);
        spots = {mask: bytes(body.mask)};
      } catch (error) { $("roi-spots").checked = false; $("roi-summary").textContent = error.message; return; }
    }
    if (D) drawMap();
  }

  // the stable ROIs: found in one half of the stims and significant in the other. Outlined on the mean image (blue: found in the odd stims, orange: found in the even ones) and their mean dF/F in the half they
  // were tested in, with the mean of them in white
  const WAY = {a_to_b: {color: "#00b7ff", label: "found in odd, tested in even"}, b_to_a: {color: "#ff9f43", label: "found in even, tested in odd"}};
  let stable = null;

  function shownWays() { return $("stable-dir").value === "both" ? Object.keys(WAY) : [$("stable-dir").value]; }

  function drawStable() {
    const ways = shownWays(), canvas = $("stable-map"), {width, height} = stable, ctx = canvas.getContext("2d"), image = ctx.createImageData(width, height), gray = bytes(stable.mean_image);
    canvas.width = width; canvas.height = height;
    const labels = ways.map(w => bytes(stable.directions[w].labels));
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const i = y * width + x;
      let rgb = [gray[i], gray[i], gray[i]];
      ways.forEach((w, n) => {
        const k = labels[n][i];
        if (!k) return;
        const edge = [x > 0 ? labels[n][i - 1] : 0, x < width - 1 ? labels[n][i + 1] : 0, y > 0 ? labels[n][i - width] : 0, y < height - 1 ? labels[n][i + width] : 0].some(v => v !== k), c = hex(WAY[w].color);
        rgb = edge ? c : rgb.map((u, m) => 0.7 * u + 0.3 * c[m]);
      });
      [image.data[4 * i], image.data[4 * i + 1], image.data[4 * i + 2], image.data[4 * i + 3]] = [...rgb, 255];
    }
    ctx.putImageData(image, 0, 0);
    const [pctx, W, H] = setup($("stable-traces")), L = 52, R = 10, T = 10, B = 34, t = stable.t, series = ways.flatMap(w => stable.directions[w].tested.map(v => [w, v]));
    pctx.font = "11px sans-serif";
    if (!series.length) { pctx.fillStyle = TEXT; pctx.textAlign = "center"; pctx.fillText("No stable ROI.", W / 2, H / 2); return; }
    const mean = t.map((_, i) => series.reduce((u, [, v]) => u + v[i], 0) / series.length), all = [...series.flatMap(([, v]) => v), ...mean], lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.08 || 0.001;
    const X = v => L + (v - t[0]) / (t[t.length - 1] - t[0]) * (W - L - R), Y = v => T + (1 - (v - lo + pad) / (hi - lo + 2 * pad)) * (H - T - B);
    pctx.fillStyle = STIM; pctx.fillRect(X(0), T, Math.max(1, X(stable.duration_ms / 1000) - X(0)), H - T - B);
    pctx.textAlign = "right"; pctx.textBaseline = "middle";
    const yTicks = TimeAxis.nice((lo - pad) * 100, (hi + pad) * 100, 5), places = decimals(yTicks);
    yTicks.forEach(p => { const v = p / 100; pctx.strokeStyle = p === 0 ? "#3b4a5b" : GRID; pctx.beginPath(); pctx.moveTo(L, Y(v)); pctx.lineTo(W - R, Y(v)); pctx.stroke(); pctx.fillStyle = TEXT; pctx.fillText(p.toFixed(places), L - 6, Y(v)); });
    pctx.save(); pctx.translate(11, T + (H - T - B) / 2); pctx.rotate(-Math.PI / 2); pctx.textAlign = "center"; pctx.fillStyle = TEXT; pctx.fillText("dF/F (%)", 0, 0); pctx.restore();
    pctx.textAlign = "center"; pctx.textBaseline = "top";
    TimeAxis.nice(t[0], t[t.length - 1], 6).forEach(v => { pctx.fillStyle = TEXT; pctx.fillText(fmt(v), X(v), H - B + 4); });
    pctx.fillText("seconds from the stim", L + (W - L - R) / 2, H - 16);
    series.forEach(([w, v]) => { pctx.strokeStyle = WAY[w].color; pctx.globalAlpha = 0.55; pctx.lineWidth = 1; pctx.beginPath(); v.forEach((u, i) => i ? pctx.lineTo(X(t[i]), Y(u)) : pctx.moveTo(X(t[i]), Y(u))); pctx.stroke(); });
    pctx.globalAlpha = MEAN_ALPHA; pctx.strokeStyle = "#ffffff"; pctx.lineWidth = 3; pctx.beginPath(); mean.forEach((u, i) => i ? pctx.lineTo(X(t[i]), Y(u)) : pctx.moveTo(X(t[i]), Y(u))); pctx.stroke(); pctx.lineWidth = 1; pctx.globalAlpha = 1;
  }

  async function loadStable() {
    stable = null;
    try {
      const res = await fetch(`/onep/${PAGE.onepId}/rois/stable/${$("roi-group").value}.json`), body = await res.json();
      if (!res.ok) throw new Error(body.message || `Request failed (${res.status})`);
      stable = body;
      const parts = Object.keys(WAY).map(w => `${WAY[w].label}: ${stable.directions[w].p.length} of ${stable.directions[w].n_rois}`);
      $("stable-summary").textContent = `Significant (p < ${stable.significance}) in the half they were not found in: ${parts.join("; ")}.`;
      $("stable-map").hidden = false; $("stable-traces").hidden = false;
      drawStable();
    } catch (error) { $("stable-summary").textContent = error.message; $("stable-map").hidden = true; $("stable-traces").hidden = true; }
  }

  // the reliable ROIs: those that respond the same way (up or down) in at least the share `hit_rate_min` of the stims with a significant sign-flip test. Green outline on the mean image for up, orange for down, the others are grey; the heat map has a row
  // per ROI (most reliable on top) and a column per stim: red up, blue down, the ROIs that are reliable are marked at the left
  let reliable = null;

  function drawReliable() {
    const {width, height} = D, canvas = $("reliable-map"), ctx = canvas.getContext("2d"), image = ctx.createImageData(width, height), gray = bytes(D.mean_image), labels = bytes(D.labels);
    canvas.width = width; canvas.height = height;
    const at = (x, y) => x < 0 || y < 0 || x >= width || y >= height ? 0 : labels[y * width + x];
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const i = y * width + x, k = labels[i], v = gray[i];
      let rgb = [v, v, v];
      if (k) {
        const edge = [at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1)].some(n => n !== k), good = reliable.reliable[k - 1], c = !good ? [120, 130, 140] : reliable.direction[k - 1] > 0 ? [55, 214, 122] : [255, 159, 67];
        rgb = edge ? c : good ? rgb.map((u, m) => 0.7 * u + 0.3 * c[m]) : rgb;
      }
      [image.data[4 * i], image.data[4 * i + 1], image.data[4 * i + 2], image.data[4 * i + 3]] = [...rgb, 255];
    }
    ctx.putImageData(image, 0, 0);
    const [pctx, W, H] = setup($("reliable-heat")), rows = reliable.effects.map((_, k) => k).sort((a, b) => reliable.hit_rate[b] - reliable.hit_rate[a] || reliable.mean[b] - reliable.mean[a]);
    const L = 40, T = 8, B = 28, R = 8, n = reliable.n_stims, cw = (W - L - R) / n, ch = Math.min(14, (H - T - B) / rows.length), scale = Math.max(...reliable.effects.flat().map(Math.abs)) || 1e-9;
    pctx.font = "10px sans-serif"; pctx.textBaseline = "middle";
    rows.forEach((k, r) => {
      reliable.effects[k].forEach((e, s) => { const a = Math.min(1, Math.abs(e) / scale); pctx.fillStyle = e >= 0 ? `rgba(255, 99, 99, ${a})` : `rgba(79, 163, 255, ${a})`; pctx.fillRect(L + s * cw, T + r * ch, Math.max(1, cw - 1), Math.max(1, ch - 1)); });
      const mark = reliable.direction[k] > 0 ? "#37d67a" : "#ff9f43"; pctx.fillStyle = reliable.reliable[k] ? mark : TEXT; pctx.textAlign = "right"; pctx.fillText(String(k + 1), L - 6, T + r * ch + ch / 2);
      if (reliable.reliable[k]) pctx.fillRect(L - 4, T + r * ch, 2, Math.max(1, ch - 1));
    });
    pctx.fillStyle = TEXT; pctx.textAlign = "center"; pctx.textBaseline = "top";
    pctx.fillText("stim", L + (W - L - R) / 2, H - B + 12);
    pctx.textAlign = "left"; pctx.fillText("1", L, H - B + 2); pctx.textAlign = "right"; pctx.fillText(String(n), W - R, H - B + 2);
  }

  async function loadReliable() {
    reliable = null;
    try {
      const res = await fetch(`/onep/${PAGE.onepId}/rois/reliable/${$("roi-group").value}.json`), body = await res.json();
      if (!res.ok) throw new Error(body.message || `Request failed (${res.status})`);
      reliable = body;
      const up = body.reliable.filter((v, k) => v && body.direction[k] > 0).length, down = body.reliable.filter((v, k) => v && body.direction[k] < 0).length;
      $("reliable-summary").textContent = `${up + down} of ${body.reliable.length} ROIs respond the same way in at least ${Math.round(body.hit_rate_min * 100)}% of the ${body.n_stims} stims with a sign-flip p < ${body.significance}: ${up} up (green), ${down} down (orange). Detrended per ROI, response = after minus before the stim.`;
      $("reliable-map").hidden = false; $("reliable-heat").hidden = false;
      drawReliable();
    } catch (error) { $("reliable-summary").textContent = error.message; $("reliable-map").hidden = true; $("reliable-heat").hidden = true; }
  }

  $("stable-dir").addEventListener("change", () => { if (stable) drawStable(); });
  $("roi-spots").addEventListener("change", toggleSpots);
  $("roi-group").addEventListener("change", () => { load(); loadStable(); });
  window.addEventListener("resize", () => { if (stable) drawStable(); if (reliable && D) drawReliable(); if (D) { drawTraces(); drawHist(); if (PAGE.tracesReady && selected >= 0) showMovie(); } });
  load();
  loadStable();
})();
