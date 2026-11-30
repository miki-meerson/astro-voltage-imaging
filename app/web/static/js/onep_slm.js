// The SLM tab of a 1P experiment: the whole-FOV widefield image with the rectangle the movie is taken from, and that rectangle enlarged with the bright spots of the blue SLM image over it.
// Data: app/services/onep_slm.py. The spots are the pixels of the blue image above a percentile; a shift moves the rectangle by whole pixels of the FOV image.
(function () {
  const $ = id => document.getElementById(id);
  const PAGE = JSON.parse($("page-data").textContent);
  const SPOT = [0, 229, 255], RECT = "#f2c14e", ZOOM = 2;  // the rectangle is drawn at ZOOM canvas pixels per image pixel, so the scale bar text is readable
  let D = null, gray = {};
  const cropBackground = () => $("slm-crop-background").value === "mean" && gray.mean ? gray.mean : null;  // the mean image of the movie is the rectangle itself: a shift does not move it

  const bytes = b64 => { const bin = atob(b64), out = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i); return out; };
  const shift = () => [Math.round(Number($("slm-dx").value) || 0), Math.round(Number($("slm-dy").value) || 0)];
  const rect = () => { const [dx, dy] = shift(); return {x: D.rect.x + dx, y: D.rect.y + dy, width: D.rect.width, height: D.rect.height}; };
  const background = () => gray[$("slm-background").value] || gray.blue;

  // the value of the blue image that `percent` of its pixels are below
  function percentile(values, percent) {
    const hist = new Uint32Array(256);
    values.forEach(v => hist[v]++);
    let seen = 0;
    for (let v = 0; v < 256; v++) { seen += hist[v]; if (seen >= values.length * percent / 100) return v; }
    return 255;
  }

  // the shift and the threshold are kept for the ROIs tab, which draws the same spots over its map
  const remember = () => { try { localStorage.setItem(`slm-${PAGE.onepId}`, JSON.stringify({dx: shift()[0], dy: shift()[1], percent: Number($("slm-threshold").value)})); } catch (error) { /* no storage: the ROIs tab uses the defaults */ } };

  function draw() {
    remember();
    const r = rect(), full = $("slm-full"), crop = $("slm-crop"), level = percentile(gray.blue, Number($("slm-threshold").value)), bg = background();
    $("slm-threshold-readout").textContent = `${Number($("slm-threshold").value).toFixed(1)}%`;
    full.width = D.width; full.height = D.height;
    const fctx = full.getContext("2d"), fimage = fctx.createImageData(D.width, D.height);
    for (let i = 0; i < D.width * D.height; i++) { const v = bg[i]; fimage.data[4 * i] = v; fimage.data[4 * i + 1] = v; fimage.data[4 * i + 2] = v; fimage.data[4 * i + 3] = 255; }
    fctx.putImageData(fimage, 0, 0);
    fctx.strokeStyle = RECT; fctx.lineWidth = Math.max(2, D.width / 300); fctx.strokeRect(r.x, r.y, r.width, r.height);
    const tile = document.createElement("canvas");
    tile.width = r.width; tile.height = r.height;
    const tctx = tile.getContext("2d"), cimage = tctx.createImageData(r.width, r.height);
    let spots = 0;
    for (let y = 0; y < r.height; y++) for (let x = 0; x < r.width; x++) {
      const fx = r.x + x, fy = r.y + y, i = y * r.width + x;
      const inside = fx >= 0 && fy >= 0 && fx < D.width && fy < D.height, mean = cropBackground(), v = mean ? mean[i] : inside ? bg[fy * D.width + fx] : 0, on = inside && gray.blue[fy * D.width + fx] > level;
      if (on) spots++;
      cimage.data[4 * i] = on ? 0.35 * v + 0.65 * SPOT[0] : v; cimage.data[4 * i + 1] = on ? 0.35 * v + 0.65 * SPOT[1] : v; cimage.data[4 * i + 2] = on ? 0.35 * v + 0.65 * SPOT[2] : v; cimage.data[4 * i + 3] = 255;
    }
    tctx.putImageData(cimage, 0, 0);
    crop.width = r.width * ZOOM; crop.height = r.height * ZOOM;
    const cctx = crop.getContext("2d");
    cctx.imageSmoothingEnabled = false;
    cctx.drawImage(tile, 0, 0, crop.width, crop.height);
    ScaleBar.draw(cctx, crop.width, crop.height, ScaleBar.umPerPixel() / ZOOM);
    $("slm-summary").textContent = `${D.blue_name} on ${D.widefield_name || "no widefield image"}. The movie covers x ${r.x} to ${r.x + r.width - 1}, y ${r.y} to ${r.y + r.height - 1} of the ${D.width} x ${D.height} px FOV image (${spots} spot pixels inside).`;
  }

  async function load() {
    try {
      const res = await fetch(`/onep/${PAGE.onepId}/slm.json`), body = await res.json();
      if (!res.ok) throw new Error(body.message || `Request failed (${res.status})`);
      try { const saved = JSON.parse(localStorage.getItem(`slm-${PAGE.onepId}`)); if (saved) { $("slm-dx").value = saved.dx; $("slm-dy").value = saved.dy; $("slm-threshold").value = saved.percent; } } catch (error) { /* no storage: the defaults */ }  // the settings of the last visit
      D = body; gray = {blue: bytes(D.blue)}; if (D.widefield) gray.widefield = bytes(D.widefield); else $("slm-background").value = "blue";
      if (D.mean) gray.mean = bytes(D.mean); else $("slm-crop-background").querySelector("[value=mean]").disabled = true;
      draw();
    } catch (error) { $("slm-summary").textContent = error.message; }
  }

  ["slm-background", "slm-crop-background", "slm-threshold", "slm-dx", "slm-dy"].forEach(id => $(id).addEventListener("input", () => { if (D) draw(); }));
  $("slm-reset").addEventListener("click", () => { $("slm-dx").value = 0; $("slm-dy").value = 0; $("slm-threshold").value = 99.5; $("slm-crop-background").value = "fov"; if (D) draw(); });
  load();
})();
