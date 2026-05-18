import { useState, useRef, useCallback, useEffect, useMemo } from "react";

// ═══════════════════════════════════════════════════════
// FFT CORE
// ═══════════════════════════════════════════════════════
function fft1d(re, im, invert) {
  const n = re.length;
  if (n === 1) return;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((2 * Math.PI) / len) * (invert ? -1 : 1);
    const wRe = Math.cos(ang), wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1, curIm = 0;
      for (let j = 0; j < len / 2; j++) {
        const a = i + j, b = a + len / 2;
        const uRe = re[a], uIm = im[a];
        const vRe = re[b] * curRe - im[b] * curIm;
        const vIm = re[b] * curIm + im[b] * curRe;
        re[a] = uRe + vRe; im[a] = uIm + vIm;
        re[b] = uRe - vRe; im[b] = uIm - vIm;
        const nr = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe; curRe = nr;
      }
    }
  }
  if (invert) { for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; } }
}
function nextPow2(v) { let p = 1; while (p < v) p <<= 1; return p; }
function fft2d(re, im, w, h, inv) {
  const rr = new Float64Array(w), ri = new Float64Array(w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) { rr[x] = re[y*w+x]; ri[x] = im[y*w+x]; }
    fft1d(rr, ri, inv);
    for (let x = 0; x < w; x++) { re[y*w+x] = rr[x]; im[y*w+x] = ri[x]; }
  }
  const cr = new Float64Array(h), ci = new Float64Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) { cr[y] = re[y*w+x]; ci[y] = im[y*w+x]; }
    fft1d(cr, ci, inv);
    for (let y = 0; y < h; y++) { re[y*w+x] = cr[y]; im[y*w+x] = ci[y]; }
  }
}
function fftShift(data, w, h) {
  const hw = w >> 1, hh = h >> 1, out = new Float64Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
    out[((y+hh)%h)*w + (x+hw)%w] = data[y*w+x];
  return out;
}
function ifftShift(data, w, h) {
  const hw = w >> 1, hh = h >> 1, out = new Float64Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const sy = (y - hh + h) % h, sx = (x - hw + w) % w;
    out[sy * w + sx] = data[y * w + x];
  }
  return out;
}

// ═══════════════════════════════════════════════════════
// COLORMAPS
// ═══════════════════════════════════════════════════════
function lerpCmap(c, t) {
  const s = t * (c.length - 1), i = Math.min(Math.floor(s), c.length - 2), f = s - i;
  return [Math.round(c[i][0]+(c[i+1][0]-c[i][0])*f), Math.round(c[i][1]+(c[i+1][1]-c[i][1])*f), Math.round(c[i][2]+(c[i+1][2]-c[i][2])*f)];
}
const CMAPS = {
  grayscale: t => { const v = Math.round(t*255); return [v,v,v]; },
  inferno: t => lerpCmap([[0,0,4],[22,11,57],[66,10,104],[106,23,110],[147,38,103],[188,55,84],[221,81,58],[243,120,25],[249,165,10],[246,213,67],[252,255,164]], t),
  viridis: t => lerpCmap([[68,1,84],[72,35,116],[64,67,135],[52,94,141],[41,120,142],[32,144,140],[34,167,132],[68,190,112],[121,209,81],[189,222,38],[253,231,37]], t),
  plasma: t => lerpCmap([[13,8,135],[75,3,161],[125,3,168],[168,34,150],[203,70,121],[229,107,93],[248,148,65],[253,195,40],[240,249,33]], t),
};
function applyColormap(val, cmap) { return (CMAPS[cmap] || CMAPS.grayscale)(Math.max(0, Math.min(1, val))); }

// ═══════════════════════════════════════════════════════
// FILTER DEFINITIONS
// ═══════════════════════════════════════════════════════
const FILTERS = [
  { key: "none", label: "None", desc: "No filter — original reconstruction" },
  { key: "lowpass", label: "Low Pass", desc: "Keeps low frequencies, removing fine detail (blur effect)" },
  { key: "highpass", label: "High Pass", desc: "Keeps high frequencies, isolating edges and fine detail" },
  { key: "bandpass", label: "Band Pass", desc: "Keeps only a specific ring of frequencies" },
  { key: "bandstop", label: "Band Stop", desc: "Removes a specific ring of frequencies (notch filter)" },
  { key: "directional", label: "Directional", desc: "Filter frequencies along a specific orientation" },
  { key: "paint", label: "Paint Mask", desc: "Draw directly on the spectrum to erase or restore frequency components" },
];

function buildMask(filter, params, w, h) {
  const mask = new Float64Array(w * h);
  const hw = w / 2, hh = h / 2;
  const maxR = Math.sqrt(hw * hw + hh * hh);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = x - hw, dy = y - hh;
      const r = Math.sqrt(dx * dx + dy * dy) / maxR;
      let v = 1;
      switch (filter) {
        case "lowpass": {
          const c = params.cutoff || 0.2, s = params.sharpness || 20;
          v = 1 / (1 + Math.pow(r / Math.max(c, 0.001), 2 * s));
          break;
        }
        case "highpass": {
          const c = params.cutoff || 0.05, s = params.sharpness || 20;
          v = 1 - 1 / (1 + Math.pow(r / Math.max(c, 0.001), 2 * s));
          break;
        }
        case "bandpass": {
          const lo = params.low || 0.05, hi = Math.max(params.high || 0.3, lo + 0.001), s = params.sharpness || 16;
          v = (1 / (1 + Math.pow(r / hi, 2 * s))) * (1 - 1 / (1 + Math.pow(r / Math.max(lo, 0.001), 2 * s)));
          break;
        }
        case "bandstop": {
          const lo = params.low || 0.05, hi = Math.max(params.high || 0.3, lo + 0.001), s = params.sharpness || 16;
          v = 1 - (1 / (1 + Math.pow(r / hi, 2 * s))) * (1 - 1 / (1 + Math.pow(r / Math.max(lo, 0.001), 2 * s)));
          break;
        }
        case "directional": {
          const angle = (params.angle || 0) * Math.PI / 180;
          const width = (params.width || 15) * Math.PI / 180;
          if (r < 0.005) { v = 1; break; }
          const a = Math.atan2(dy, dx);
          let d1 = Math.abs(a - angle); if (d1 > Math.PI) d1 = 2*Math.PI - d1;
          let d2 = Math.abs(a - angle - Math.PI); if (d2 > Math.PI) d2 = 2*Math.PI - d2;
          let d3 = Math.abs(a - angle + Math.PI); if (d3 > Math.PI) d3 = 2*Math.PI - d3;
          const minD = Math.min(d1, d2, d3);
          v = params.mode === "remove"
            ? 1 - Math.exp(-minD*minD / (2*width*width))
            : Math.exp(-minD*minD / (2*width*width));
          break;
        }
        default: v = 1;
      }
      mask[y * w + x] = v;
    }
  }
  return mask;
}

// ═══════════════════════════════════════════════════════
// STYLES
// ═══════════════════════════════════════════════════════
const S = {
  bg: "#0a0a0f", panel: "#111119", panelBorder: "#1e1e2a", deep: "#08080d",
  accent: "#f97316", accentGlow: "rgba(249,115,22,0.3)", accentSoft: "rgba(249,115,22,0.15)",
  accentBorder: "rgba(249,115,22,0.3)", text: "#e8e6e1", textDim: "#6b6b7b",
  textMuted: "#55556a", textBright: "#c8c8d0",
  font: "'JetBrains Mono','Fira Code','SF Mono',monospace",
};
const pill = (active) => ({
  padding: "6px 13px", background: active ? S.accentSoft : "transparent",
  color: active ? "#fb923c" : S.textDim,
  border: active ? `1px solid ${S.accentBorder}` : "1px solid transparent",
  borderRadius: "6px", fontSize: "11px", fontWeight: 600, cursor: "pointer",
  fontFamily: S.font, transition: "all 0.15s", whiteSpace: "nowrap",
});
const sliderLabel = { fontSize: "10px", color: S.textDim, textTransform: "uppercase", letterSpacing: "0.08em" };
const sliderVal = { fontSize: "12px", color: "#fb923c", fontWeight: 700, fontFamily: S.font, minWidth: 38, textAlign: "right" };
const sliderInput = { width: "100%", accentColor: S.accent, cursor: "pointer", height: 4 };
const cardHead = {
  padding: "10px 16px", borderBottom: `1px solid ${S.panelBorder}`,
  fontSize: "10px", fontWeight: 700, color: S.textDim,
  textTransform: "uppercase", letterSpacing: "0.12em",
};

// ═══════════════════════════════════════════════════════
// COMPONENT
// ═══════════════════════════════════════════════════════
export default function FourierTransformTool() {
  const [imageSrc, setImageSrc] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [fftData, setFftData] = useState(null);
  const [visMode, setVisMode] = useState("magnitude");
  const [colormap, setColormap] = useState("inferno");
  const [logScale, setLogScale] = useState(true);
  const [dragOver, setDragOver] = useState(false);

  const [activeFilter, setActiveFilter] = useState("none");
  const [filterParams, setFilterParams] = useState({
    cutoff: 0.2, sharpness: 10, low: 0.05, high: 0.3,
    angle: 0, width: 15, mode: "keep",
  });
  const [paintMask, setPaintMask] = useState(null);
  const [paintMode, setPaintMode] = useState("erase");
  const [brushSize, setBrushSize] = useState(12);
  const isPainting = useRef(false);

  const inputRef = useRef(null);
  const spectrumRef = useRef(null);
  const resultRef = useRef(null);
  const maskOverlayRef = useRef(null);

  const handleFile = useCallback((file) => {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = (e) => { setImageSrc(e.target.result); setFftData(null); setPaintMask(null); setActiveFilter("none"); };
    reader.readAsDataURL(file);
  }, []);

  const processImage = useCallback(() => {
    if (!imageSrc) return;
    setProcessing(true);
    setTimeout(() => {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        const maxDim = 512;
        let sw = img.width, sh = img.height;
        if (sw > maxDim || sh > maxDim) {
          const scale = maxDim / Math.max(sw, sh);
          sw = Math.round(sw * scale); sh = Math.round(sh * scale);
        }
        c.width = sw; c.height = sh;
        const ctx = c.getContext("2d");
        ctx.drawImage(img, 0, 0, sw, sh);
        const pixels = ctx.getImageData(0, 0, sw, sh).data;
        const gray = new Float64Array(sw * sh);
        for (let i = 0; i < sw * sh; i++)
          gray[i] = 0.299*pixels[i*4] + 0.587*pixels[i*4+1] + 0.114*pixels[i*4+2];
        const w = nextPow2(sw), h = nextPow2(sh);
        const re = new Float64Array(w * h), im = new Float64Array(w * h);
        for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) re[y*w+x] = gray[y*sw+x];
        fft2d(re, im, w, h, false);
        const mag = new Float64Array(w * h), phase = new Float64Array(w * h);
        for (let i = 0; i < w * h; i++) {
          mag[i] = Math.sqrt(re[i]*re[i] + im[i]*im[i]);
          phase[i] = Math.atan2(im[i], re[i]);
        }
        const pm = new Float64Array(w * h); pm.fill(1);
        setPaintMask(pm);
        setFftData({ re: new Float64Array(re), im: new Float64Array(im), mag, phase, w, h, origW: sw, origH: sh });
        setProcessing(false);
      };
      img.src = imageSrc;
    }, 50);
  }, [imageSrc]);

  // ── Combined mask ──
  const combinedMask = useMemo(() => {
    if (!fftData) return null;
    const { w, h } = fftData;
    if (activeFilter === "paint") return paintMask || (() => { const m = new Float64Array(w*h); m.fill(1); return m; })();
    if (activeFilter === "none") return null;
    return buildMask(activeFilter, filterParams, w, h);
  }, [fftData, activeFilter, filterParams, paintMask]);

  // ── Render spectrum ──
  useEffect(() => {
    if (!fftData || !spectrumRef.current) return;
    const { mag, phase, w, h } = fftData;
    const canvas = spectrumRef.current;
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d");
    const imgData = ctx.createImageData(w, h);
    if (visMode === "magnitude") {
      const shifted = fftShift(mag, w, h);
      let maxVal = 0;
      for (let i = 0; i < shifted.length; i++) {
        const v = logScale ? Math.log1p(shifted[i]) : shifted[i];
        if (v > maxVal) maxVal = v;
      }
      for (let i = 0; i < w * h; i++) {
        const raw = logScale ? Math.log1p(shifted[i]) : shifted[i];
        const [r, g, b] = applyColormap(maxVal > 0 ? raw / maxVal : 0, colormap);
        imgData.data[i*4] = r; imgData.data[i*4+1] = g; imgData.data[i*4+2] = b; imgData.data[i*4+3] = 255;
      }
    } else {
      const sp = fftShift(phase, w, h);
      for (let i = 0; i < w * h; i++) {
        const [r, g, b] = applyColormap((sp[i] + Math.PI) / (2*Math.PI), colormap);
        imgData.data[i*4] = r; imgData.data[i*4+1] = g; imgData.data[i*4+2] = b; imgData.data[i*4+3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [fftData, visMode, colormap, logScale]);

  // ── Render mask overlay ──
  useEffect(() => {
    if (!fftData || !maskOverlayRef.current) return;
    const { w, h } = fftData;
    const canvas = maskOverlayRef.current;
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (!combinedMask) return;
    const imgData = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const alpha = Math.round((1 - combinedMask[i]) * 140);
      imgData.data[i*4] = 255; imgData.data[i*4+1] = 30; imgData.data[i*4+2] = 30; imgData.data[i*4+3] = alpha;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [fftData, combinedMask]);

  // ── Reconstruct filtered image ──
  useEffect(() => {
    if (!fftData || !resultRef.current) return;
    const { re: origRe, im: origIm, w, h, origW, origH } = fftData;
    const canvas = resultRef.current;
    canvas.width = origW; canvas.height = origH;
    const ctx = canvas.getContext("2d");
    const reF = new Float64Array(origRe), imF = new Float64Array(origIm);
    if (combinedMask) {
      const um = ifftShift(combinedMask, w, h);
      for (let i = 0; i < w * h; i++) { reF[i] *= um[i]; imF[i] *= um[i]; }
    }
    fft2d(reF, imF, w, h, true);
    let minV = Infinity, maxV = -Infinity;
    for (let y = 0; y < origH; y++) for (let x = 0; x < origW; x++) {
      const v = reF[y*w+x]; if (v < minV) minV = v; if (v > maxV) maxV = v;
    }
    const imgData = ctx.createImageData(origW, origH);
    for (let y = 0; y < origH; y++) for (let x = 0; x < origW; x++) {
      const idx = y * origW + x;
      const norm = maxV > minV ? (reF[y*w+x] - minV) / (maxV - minV) : 0;
      const v = Math.round(Math.max(0, Math.min(255, norm * 255)));
      imgData.data[idx*4] = v; imgData.data[idx*4+1] = v; imgData.data[idx*4+2] = v; imgData.data[idx*4+3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [fftData, combinedMask]);

  // ── Draw input preview ──
  useEffect(() => {
    if (!imageSrc || !inputRef.current) return;
    const img = new Image();
    img.onload = () => {
      const c = inputRef.current; const maxDim = 512;
      let sw = img.width, sh = img.height;
      if (sw > maxDim || sh > maxDim) { const s = maxDim / Math.max(sw, sh); sw = Math.round(sw * s); sh = Math.round(sh * s); }
      c.width = sw; c.height = sh;
      c.getContext("2d").drawImage(img, 0, 0, sw, sh);
    };
    img.src = imageSrc;
  }, [imageSrc]);

  // ── Paint handlers ──
  const paintAt = useCallback((e) => {
    if (!fftData || !paintMask || activeFilter !== "paint") return;
    const canvas = maskOverlayRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const sx = fftData.w / rect.width, sy = fftData.h / rect.height;
    const cx = (e.clientX - rect.left) * sx, cy = (e.clientY - rect.top) * sy;
    const r = brushSize, val = paintMode === "erase" ? 0 : 1;
    const newMask = new Float64Array(paintMask);
    const { w, h } = fftData;
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      if (dx*dx + dy*dy > r*r) continue;
      const px = Math.round(cx+dx), py = Math.round(cy+dy);
      if (px >= 0 && px < w && py >= 0 && py < h) newMask[py*w+px] = val;
    }
    setPaintMask(newMask);
  }, [fftData, paintMask, activeFilter, paintMode, brushSize]);

  const handlePaintDown = useCallback((e) => { if (activeFilter !== "paint") return; isPainting.current = true; paintAt(e); }, [activeFilter, paintAt]);
  const handlePaintMove = useCallback((e) => { if (isPainting.current) paintAt(e); }, [paintAt]);
  const handlePaintUp = useCallback(() => { isPainting.current = false; }, []);

  const resetPaintMask = useCallback(() => {
    if (!fftData) return;
    const m = new Float64Array(fftData.w * fftData.h); m.fill(1); setPaintMask(m);
  }, [fftData]);

  const downloadResult = () => {
    if (!resultRef.current) return;
    const link = document.createElement("a");
    link.download = `fourier_filtered_${activeFilter}.png`;
    link.href = resultRef.current.toDataURL(); link.click();
  };

  const setParam = (k, v) => setFilterParams(p => ({ ...p, [k]: v }));

  // ═══════════════════════════════════════════════════════
  // RENDER
  // ═══════════════════════════════════════════════════════
  return (
    <div style={{ minHeight: "100vh", background: S.bg, color: S.text, fontFamily: S.font }}>
      {/* Header */}
      <div style={{
        borderBottom: `1px solid ${S.panelBorder}`, padding: "18px 24px",
        display: "flex", alignItems: "center", gap: 12,
        background: "linear-gradient(180deg,#0f0f18,#0a0a0f)",
      }}>
        <div style={{
          width: 36, height: 36, background: `linear-gradient(135deg,${S.accent},#fb923c)`,
          borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 16, fontWeight: 800, color: S.bg, boxShadow: `0 0 18px ${S.accentGlow}`,
        }}>ƒ</div>
        <div>
          <div style={{ fontSize: 16, fontWeight: 700, letterSpacing: "-0.02em", color: "#f5f5f0" }}>Fourier Transform Studio</div>
          <div style={{ fontSize: 10, color: S.textDim, letterSpacing: "0.08em", textTransform: "uppercase", marginTop: 1 }}>
            2D FFT · Frequency Filters · Spectral Painting · Live Reconstruction
          </div>
        </div>
      </div>

      <div style={{ padding: 20, maxWidth: 1200, margin: "0 auto" }}>

        {/* Upload */}
        {!imageSrc && (
          <div
            onDragOver={e => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={e => { e.preventDefault(); setDragOver(false); handleFile(e.dataTransfer.files[0]); }}
            onClick={() => { const inp = document.createElement("input"); inp.type="file"; inp.accept="image/*"; inp.onchange=ev=>handleFile(ev.target.files[0]); inp.click(); }}
            style={{
              border: `2px dashed ${dragOver ? S.accent : "#2a2a3a"}`, borderRadius: 16, padding: "70px 40px",
              textAlign: "center", cursor: "pointer",
              background: dragOver ? "rgba(249,115,22,0.04)" : "rgba(255,255,255,0.01)", transition: "all 0.3s",
            }}
          >
            <div style={{ width: 64, height: 64, margin: "0 auto 16px", background: "rgba(249,115,22,0.1)", borderRadius: "50%", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 28 }}>🖼</div>
            <div style={{ fontSize: 15, fontWeight: 600, color: S.textBright, marginBottom: 6 }}>Drop an image here or click to upload</div>
            <div style={{ fontSize: 12, color: S.textMuted }}>PNG, JPG, WebP · Images resized to 512px max</div>
          </div>
        )}

        {/* Pre-process */}
        {imageSrc && !fftData && (
          <div style={{ textAlign: "center" }}>
            <div style={{ background: S.panel, borderRadius: 10, border: `1px solid ${S.panelBorder}`, overflow: "hidden", display: "inline-block", marginBottom: 16 }}>
              <div style={cardHead}>Input Preview</div>
              <div style={{ padding: 12, background: S.deep }}>
                <canvas ref={inputRef} style={{ maxWidth: 420, height: "auto", borderRadius: 3 }} />
              </div>
            </div>
            <div>
              <button onClick={processImage} disabled={processing} style={{
                padding: "11px 28px", background: processing ? "#333" : `linear-gradient(135deg,${S.accent},#ea580c)`,
                color: processing ? "#888" : "#fff", border: "none", borderRadius: 8, fontWeight: 700, fontSize: 13,
                cursor: processing ? "wait" : "pointer", fontFamily: S.font,
                boxShadow: processing ? "none" : `0 0 18px ${S.accentGlow}`, transition: "all 0.2s",
              }}>{processing ? "Computing FFT…" : "▶  Apply Fourier Transform"}</button>
              <button onClick={() => { setImageSrc(null); setFftData(null); }} style={{
                padding: "11px 20px", background: "transparent", color: S.textDim,
                border: `1px solid ${S.panelBorder}`, borderRadius: 8, fontSize: 12, fontWeight: 600,
                cursor: "pointer", fontFamily: S.font, marginLeft: 10,
              }}>Change</button>
            </div>
          </div>
        )}

        {/* ══════ Main Workspace ══════ */}
        {fftData && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>

            {/* Top bar */}
            <div style={{
              display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center",
              padding: "10px 14px", background: S.panel, borderRadius: 9, border: `1px solid ${S.panelBorder}`,
            }}>
              <div style={{ display: "flex", gap: 2, background: S.deep, borderRadius: 6, padding: 2 }}>
                {[{k:"magnitude",l:"Magnitude"},{k:"phase",l:"Phase"}].map(m =>
                  <button key={m.k} onClick={() => setVisMode(m.k)} style={pill(visMode===m.k)}>{m.l}</button>
                )}
              </div>
              <div style={{ display: "flex", gap: 2, background: S.deep, borderRadius: 6, padding: 2 }}>
                {["grayscale","inferno","viridis","plasma"].map(c =>
                  <button key={c} onClick={() => setColormap(c)} style={{
                    ...pill(colormap===c), color: colormap===c ? S.textBright : S.textMuted,
                    background: colormap===c ? "rgba(249,115,22,0.08)" : "transparent",
                  }}>{c[0].toUpperCase()+c.slice(1)}</button>
                )}
              </div>
              {visMode==="magnitude" && (
                <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, color: S.textDim, cursor: "pointer" }}>
                  <input type="checkbox" checked={logScale} onChange={e=>setLogScale(e.target.checked)} style={{ accentColor: S.accent }} />Log
                </label>
              )}
              <div style={{ flex: 1 }} />
              <button onClick={downloadResult} style={{ ...pill(false), border: `1px solid ${S.panelBorder}`, color: S.textDim }}>↓ Save Result</button>
              <button onClick={() => { setImageSrc(null); setFftData(null); setPaintMask(null); setActiveFilter("none"); }}
                style={{ ...pill(false), border: `1px solid ${S.panelBorder}`, color: S.textDim }}>Reset</button>
            </div>

            {/* Three panels */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
              {/* Original */}
              <div style={{ background: S.panel, borderRadius: 9, border: `1px solid ${S.panelBorder}`, overflow: "hidden" }}>
                <div style={cardHead}>Original</div>
                <div style={{ padding: 8, background: S.deep, display: "flex", justifyContent: "center", alignItems: "center", minHeight: 160 }}>
                  <canvas ref={inputRef} style={{ maxWidth: "100%", height: "auto", borderRadius: 2 }} />
                </div>
              </div>

              {/* Spectrum + overlay */}
              <div style={{ background: S.panel, borderRadius: 9, border: `1px solid ${S.panelBorder}`, overflow: "hidden" }}>
                <div style={{ ...cardHead, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span>Spectrum{combinedMask ? " · Masked" : ""}</span>
                  {activeFilter === "paint" && <span style={{ color: "#fb923c", fontSize: 10, fontWeight: 600 }}>🖌 PAINT MODE</span>}
                </div>
                <div style={{ padding: 8, background: S.deep, display: "flex", justifyContent: "center", alignItems: "center", minHeight: 160, position: "relative" }}>
                  <div style={{ position: "relative", display: "inline-block" }}>
                    <canvas ref={spectrumRef} style={{ maxWidth: "100%", height: "auto", borderRadius: 2, display: "block" }} />
                    <canvas ref={maskOverlayRef}
                      onMouseDown={handlePaintDown} onMouseMove={handlePaintMove}
                      onMouseUp={handlePaintUp} onMouseLeave={handlePaintUp}
                      style={{
                        position: "absolute", top: 0, left: 0, width: "100%", height: "100%", borderRadius: 2,
                        cursor: activeFilter === "paint" ? "crosshair" : "default",
                      }}
                    />
                  </div>
                </div>
              </div>

              {/* Result */}
              <div style={{ background: S.panel, borderRadius: 9, border: `1px solid ${S.panelBorder}`, overflow: "hidden" }}>
                <div style={cardHead}>Filtered Result (IFFT)</div>
                <div style={{ padding: 8, background: S.deep, display: "flex", justifyContent: "center", alignItems: "center", minHeight: 160 }}>
                  <canvas ref={resultRef} style={{ maxWidth: "100%", height: "auto", borderRadius: 2 }} />
                </div>
              </div>
            </div>

            {/* ══════ Filter Controls ══════ */}
            <div style={{ background: S.panel, borderRadius: 9, border: `1px solid ${S.panelBorder}`, overflow: "hidden" }}>
              <div style={cardHead}>Frequency Domain Manipulation</div>
              <div style={{ padding: "12px 16px" }}>
                {/* Filter selector */}
                <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 14 }}>
                  {FILTERS.map(f =>
                    <button key={f.key} onClick={() => setActiveFilter(f.key)}
                      style={{ ...pill(activeFilter===f.key), padding: "7px 15px" }}>{f.label}</button>
                  )}
                </div>

                <div style={{ fontSize: 12, color: S.textDim, marginBottom: 14, lineHeight: 1.5 }}>
                  {FILTERS.find(f => f.key===activeFilter)?.desc}
                </div>

                {/* Per-filter controls */}
                {(activeFilter==="lowpass" || activeFilter==="highpass") && (
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, maxWidth: 500 }}>
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                        <span style={sliderLabel}>Cutoff Radius</span><span style={sliderVal}>{filterParams.cutoff.toFixed(2)}</span>
                      </div>
                      <input type="range" min="0.005" max="0.5" step="0.005" value={filterParams.cutoff}
                        onChange={e=>setParam("cutoff",+e.target.value)} style={sliderInput} />
                    </div>
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                        <span style={sliderLabel}>Roll-off Sharpness</span><span style={sliderVal}>{filterParams.sharpness}</span>
                      </div>
                      <input type="range" min="1" max="40" step="1" value={filterParams.sharpness}
                        onChange={e=>setParam("sharpness",+e.target.value)} style={sliderInput} />
                    </div>
                  </div>
                )}

                {(activeFilter==="bandpass" || activeFilter==="bandstop") && (
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 14, maxWidth: 720 }}>
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                        <span style={sliderLabel}>Inner Radius</span><span style={sliderVal}>{filterParams.low.toFixed(3)}</span>
                      </div>
                      <input type="range" min="0.001" max="0.5" step="0.001" value={filterParams.low}
                        onChange={e=>setParam("low",+e.target.value)} style={sliderInput} />
                    </div>
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                        <span style={sliderLabel}>Outer Radius</span><span style={sliderVal}>{filterParams.high.toFixed(3)}</span>
                      </div>
                      <input type="range" min="0.001" max="0.5" step="0.001" value={filterParams.high}
                        onChange={e=>setParam("high",+e.target.value)} style={sliderInput} />
                    </div>
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                        <span style={sliderLabel}>Roll-off</span><span style={sliderVal}>{filterParams.sharpness}</span>
                      </div>
                      <input type="range" min="1" max="40" step="1" value={filterParams.sharpness}
                        onChange={e=>setParam("sharpness",+e.target.value)} style={sliderInput} />
                    </div>
                  </div>
                )}

                {activeFilter==="directional" && (
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 14, maxWidth: 720 }}>
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                        <span style={sliderLabel}>Angle</span><span style={sliderVal}>{filterParams.angle}°</span>
                      </div>
                      <input type="range" min="-180" max="180" step="1" value={filterParams.angle}
                        onChange={e=>setParam("angle",+e.target.value)} style={sliderInput} />
                    </div>
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                        <span style={sliderLabel}>Width</span><span style={sliderVal}>{filterParams.width}°</span>
                      </div>
                      <input type="range" min="2" max="90" step="1" value={filterParams.width}
                        onChange={e=>setParam("width",+e.target.value)} style={sliderInput} />
                    </div>
                    <div>
                      <div style={sliderLabel}>Mode</div>
                      <div style={{ display: "flex", gap: 4, marginTop: 6 }}>
                        <button onClick={()=>setParam("mode","keep")} style={pill(filterParams.mode==="keep")}>Keep</button>
                        <button onClick={()=>setParam("mode","remove")} style={pill(filterParams.mode==="remove")}>Remove</button>
                      </div>
                    </div>
                  </div>
                )}

                {activeFilter==="paint" && (
                  <div style={{ display: "flex", gap: 18, alignItems: "flex-end", flexWrap: "wrap" }}>
                    <div style={{ minWidth: 160 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                        <span style={sliderLabel}>Brush Size</span><span style={sliderVal}>{brushSize}px</span>
                      </div>
                      <input type="range" min="2" max="60" step="1" value={brushSize}
                        onChange={e=>setBrushSize(+e.target.value)} style={sliderInput} />
                    </div>
                    <div style={{ display: "flex", gap: 4 }}>
                      <button onClick={()=>setPaintMode("erase")} style={pill(paintMode==="erase")}>✕ Erase Freqs</button>
                      <button onClick={()=>setPaintMode("restore")} style={pill(paintMode==="restore")}>✓ Restore Freqs</button>
                    </div>
                    <button onClick={resetPaintMask} style={{ ...pill(false), border: `1px solid ${S.panelBorder}`, color: S.textDim }}>Reset Mask</button>
                  </div>
                )}
              </div>
            </div>

            {/* Info bar */}
            <div style={{
              padding: "10px 14px", background: S.panel, borderRadius: 9, border: `1px solid ${S.panelBorder}`,
              display: "flex", gap: 24, flexWrap: "wrap", fontSize: 12,
            }}>
              {[["Image",`${fftData.origW}×${fftData.origH}`],["FFT",`${fftData.w}×${fftData.h}`],
                ["Bins",(fftData.w*fftData.h).toLocaleString()],["Filter",FILTERS.find(f=>f.key===activeFilter)?.label],
              ].map(([l,v]) => (
                <div key={l}><div style={{ ...sliderLabel, marginBottom: 2 }}>{l}</div><div style={{ color: S.textBright, fontWeight: 600 }}>{v}</div></div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
