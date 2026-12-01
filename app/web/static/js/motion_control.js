// The plots of the motion regression in the Motion tab of a cell (#motion-control-data): for every cluster the trace before the regression (solid) and after it (dashed) on the same
// axes, and the histogram of the variance explained by motion over all pixels with the cell's clusters marked on it. Plots keep a dark background in both themes.
(() => {
  const dataElement = document.getElementById("motion-control-data");
  if (!dataElement) return;
  const control = JSON.parse(dataElement.textContent);
  const clusters = control.clusters || [];  // the whole-field page has no cell: the histogram alone
  const FONT = '12px "Segoe UI", system-ui, sans-serif';
  const PAD = {left: 52, right: 14, top: 12, bottom: 34};

  const frame = (ctx, width, height) => ({x0: PAD.left, y0: PAD.top, x1: width - PAD.right, y1: height - PAD.bottom});

  function message(ctx, width, height, text) {
    ctx.fillStyle = "#7f8c9b";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, width / 2, height / 2);
  }

  // one cluster: its trace before (solid) and after (dashed) the regression, in percent of the baseline, against seconds from the spike
  function drawTraces(canvas, cluster) {
    const [ctx, width, height] = PlotCanvas.setup(canvas);
    ctx.font = FONT;
    const traces = [["before", cluster.original, []], ["after", cluster.twin, [6, 4]]].filter(([, side]) => side !== null);
    const plot = frame(ctx, width, height);
    const times = traces.flatMap(([, side]) => side.t);
    const peak = Math.max(0.005, ...traces.flatMap(([, side]) => side.trace.map(Math.abs))) * 1.15;
    const [t0, t1] = [Math.min(...times), Math.max(...times)];
    const x = t => plot.x0 + (t - t0) / Math.max(t1 - t0, 1e-6) * (plot.x1 - plot.x0);
    const y = v => plot.y1 - (v + peak) / (2 * peak) * (plot.y1 - plot.y0);
    ctx.strokeStyle = "#26303a";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#aeb9c6";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of TimeAxis.nice(-peak, peak, 5)) {
      ctx.beginPath(); ctx.moveTo(plot.x0, y(v)); ctx.lineTo(plot.x1, y(v)); ctx.stroke();
      ctx.fillText(`${PlotCanvas.format(v * 100)}%`, plot.x0 - 8, y(v));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const s of TimeAxis.ticks(t0 / control.fps, t1 / control.fps, 5, TimeAxis.nice)) ctx.fillText(String(s), x(s * control.fps), plot.y1 + 6);
    ctx.fillText("seconds from the spike", (plot.x0 + plot.x1) / 2, plot.y1 + 20);
    if (t0 <= 0 && 0 <= t1) {
      ctx.strokeStyle = "#5d6a78";
      ctx.beginPath(); ctx.moveTo(x(0), plot.y0); ctx.lineTo(x(0), plot.y1); ctx.stroke();
    }
    // before: thick in the colour of the sign; after: thin, white and dashed on top of it (the two are close, so the dashes show on the thick line)
    const style = dash => dash.length ? ["#ffffff", 1.5] : [Polarity.color(cluster.polarity), 3];
    for (const [, side, dash] of traces) {
      [ctx.strokeStyle, ctx.lineWidth] = style(dash);
      ctx.setLineDash(dash);
      ctx.beginPath();
      side.t.forEach((t, i) => (i ? ctx.lineTo(x(t), y(side.trace[i])) : ctx.moveTo(x(t), y(side.trace[i]))));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    traces.forEach(([name, , dash], i) => {  // the key: a sample of each line and its name
      [ctx.strokeStyle, ctx.lineWidth] = style(dash);
      ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(plot.x0 + 8, plot.y0 + 10 + 16 * i); ctx.lineTo(plot.x0 + 30, plot.y0 + 10 + 16 * i); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#aeb9c6";
      ctx.fillText(name === "before" ? "before regression" : cluster.status === "lost" ? "after regression (lost)" : "after regression", plot.x0 + 36, plot.y0 + 4 + 16 * i);
    });
    if (traces.length === 1) {
      ctx.fillStyle = "#7f8c9b";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(cluster.original === null ? "no cluster before the regression" : "no cluster after the regression", (plot.x0 + plot.x1) / 2, plot.y1 - 18);
    }
  }

  // the variance explained by motion in every pixel (bar height on a log scale: most pixels explain almost nothing) with the clusters of the cell marked at their mean
  function drawHistogram(canvas) {
    const [ctx, width, height] = PlotCanvas.setup(canvas);
    ctx.font = FONT;
    const plot = frame(ctx, width, height), {edges, counts} = control.hist;
    const lo = edges[0], hi = edges[edges.length - 1], top = Math.log1p(Math.max(...counts));
    const x = v => plot.x0 + (v - lo) / (hi - lo) * (plot.x1 - plot.x0);
    ctx.fillStyle = "#3a4a5b";
    counts.forEach((count, i) => {
      const bar = Math.log1p(count) / top * (plot.y1 - plot.y0);
      ctx.fillRect(x(edges[i]) + 1, plot.y1 - bar, Math.max(1, x(edges[i + 1]) - x(edges[i]) - 1), bar);
    });
    ctx.strokeStyle = "#5d6a78";
    ctx.beginPath(); ctx.moveTo(plot.x0, plot.y1); ctx.lineTo(plot.x1, plot.y1); ctx.stroke();
    ctx.fillStyle = "#aeb9c6";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of TimeAxis.nice(lo, hi, 5)) ctx.fillText(PlotCanvas.format(v), x(v), plot.y1 + 6);
    ctx.fillText("variance explained by motion (R²) in a pixel", (plot.x0 + plot.x1) / 2, plot.y1 + 20);
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText("pixels, log scale", plot.x1, plot.y0);
    ctx.lineWidth = 2;
    for (const cluster of clusters) {
      ctx.strokeStyle = Polarity.color(cluster.polarity);
      ctx.beginPath(); ctx.moveTo(x(Math.min(cluster.r2, hi)), plot.y0 + 14); ctx.lineTo(x(Math.min(cluster.r2, hi)), plot.y1); ctx.stroke();
    }
    if (control.clusters && !clusters.length) message(ctx, width, height, "this cell has no cluster");
  }

  const filter = document.getElementById("motion-status");  // show only the clusters of one status (the map and the histogram always stay)
  const applyFilter = () => document.querySelectorAll(".card[data-status]").forEach(card => { card.hidden = !!filter.value && card.dataset.status !== filter.value; });
  const redraw = () => {
    document.querySelectorAll("canvas.motion-control-plot").forEach(canvas => drawTraces(canvas, clusters[Number(canvas.dataset.control)]));
    document.querySelectorAll("canvas.motion-control-hist").forEach(drawHistogram);
  };
  if (filter) filter.addEventListener("change", () => { applyFilter(); redraw(); });  // the plots of cards that were hidden have no size: draw them again
  redraw();
  window.addEventListener("resize", redraw);
})();
