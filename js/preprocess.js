// Replica exacta del preprocesamiento de MATLAB:
//   readTemperatureTxt.m  -> parseTemperatureTxt
//   loadTxtTensor.m       -> imresize(A,[H W],'bilinear') + normalizacion min-max
// imresize de MATLAB usa antialiasing al reducir y reflejo simetrico en los bordes.

export function parseTemperatureTxt(text) {
  const rows = [];
  let width = 0;
  for (const line of text.split(/\r?\n/)) {
    const toks = line.trim().split(/[\s;,]+/).filter(Boolean);
    if (!toks.length) continue;
    const row = toks.map(Number);
    rows.push(row);
    width = Math.max(width, row.length);
  }
  if (!rows.length) throw new Error('Archivo vacío o ilegible');
  // Matriz rectangular (celdas faltantes = NaN, como readmatrix)
  let A = rows.map(r => { const o = new Float64Array(width).fill(NaN); o.set(r); return o; });
  // Quitar columnas y filas completamente NaN
  const keepCol = [];
  for (let j = 0; j < width; j++) if (A.some(r => !Number.isNaN(r[j]))) keepCol.push(j);
  A = A.filter(r => keepCol.some(j => !Number.isNaN(r[j])))
       .map(r => Float64Array.from(keepCol, j => r[j]));
  const H = A.length, W = keepCol.length;
  if (!H || !W) throw new Error('El archivo no contiene números');
  const data = new Float64Array(H * W);
  let sum = 0, n = 0, hasNaN = false;
  for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
    const v = A[i][j]; data[i * W + j] = v;
    if (Number.isNaN(v)) hasNaN = true; else { sum += v; n++; }
  }
  if (hasNaN) { const m = sum / n; for (let k = 0; k < data.length; k++) if (Number.isNaN(data[k])) data[k] = m; }
  return { data, rows: H, cols: W };
}

// Pesos de imresize (kernel triangular = 'bilinear')
function contributions(inLen, outLen) {
  const scale = outLen / inLen;
  const tri = x => { const a = Math.abs(x); return a <= 1 ? 1 - a : 0; };
  let kw = 2, h = tri;
  if (scale < 1) { h = x => scale * tri(scale * x); kw = kw / scale; }
  const P = Math.ceil(kw) + 2;
  const aux = [];
  for (let i = 1; i <= inLen; i++) aux.push(i);
  for (let i = inLen; i >= 1; i--) aux.push(i);
  const out = [];
  for (let x = 1; x <= outLen; x++) {
    const u = x / scale + 0.5 * (1 - 1 / scale);
    const left = Math.floor(u - kw / 2);
    const idx = [], w = [];
    let s = 0;
    for (let p = 0; p < P; p++) {
      const k = left + p, wt = h(u - k);
      if (wt === 0) continue;
      const m = ((k - 1) % aux.length + aux.length) % aux.length;
      idx.push(aux[m] - 1); w.push(wt); s += wt;
    }
    out.push({ idx, w: w.map(v => v / s) });
  }
  return out;
}

export function imresizeBilinear(img, outH, outW) {
  const { data, rows, cols } = img;
  // Primero columnas (ancho), luego filas (alto); separable, en doble precision
  const cw = contributions(cols, outW);
  const tmp = new Float64Array(rows * outW);
  for (let i = 0; i < rows; i++) {
    const base = i * cols;
    for (let j = 0; j < outW; j++) {
      const { idx, w } = cw[j]; let v = 0;
      for (let k = 0; k < idx.length; k++) v += w[k] * data[base + idx[k]];
      tmp[i * outW + j] = v;
    }
  }
  const ch = contributions(rows, outH);
  const out = new Float64Array(outH * outW);
  for (let i = 0; i < outH; i++) {
    const { idx, w } = ch[i];
    for (let j = 0; j < outW; j++) {
      let v = 0;
      for (let k = 0; k < idx.length; k++) v += w[k] * tmp[idx[k] * outW + j];
      out[i * outW + j] = v;
    }
  }
  return { data: out, rows: outH, cols: outW };
}

// loadTxtTensor.m: resize -> single -> (A-min)/(max-min)
export function toInputTensor(img, H = 640, W = 480) {
  const r = imresizeBilinear(img, H, W);
  const f = Float32Array.from(r.data);
  let mn = Infinity, mx = -Infinity;
  for (const v of f) { if (v < mn) mn = v; if (v > mx) mx = v; }
  if (mx > mn) { const d = Math.fround(mx - mn); for (let k = 0; k < f.length; k++) f[k] = (f[k] - mn) / d; }
  else f.fill(0);
  return f; // fila-mayor, H x W  (= NCHW con N=C=1)
}
