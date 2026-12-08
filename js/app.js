import { parseTemperatureTxt, toInputTensor } from './preprocess.js';

const CLASSES = ['Healthy', 'Sick'];
const H = 640, W = 480;

ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? navigator.hardwareConcurrency : 1;

const $ = s => document.querySelector(s);
const statusEl = $('#status');
const resultsEl = $('#results');
let sessionPromise = null;

function getSession() {
  sessionPromise ??= ort.InferenceSession.create(
    new URL('../model/modelo.onnx', import.meta.url).href,
    { executionProviders: ['wasm'] });
  return sessionPromise;
}
getSession().then(() => setStatus('Modelo listo. Sube tus archivos .txt.'))
            .catch(e => setStatus('No se pudo cargar el modelo: ' + e.message, true));

function setStatus(msg, err = false) { statusEl.textContent = msg; statusEl.classList.toggle('error', err); }

// Agrupa por carpeta (un paciente = una carpeta). Archivos sueltos = un paciente.
function groupByPatient(files) {
  const groups = new Map();
  for (const f of files) {
    if (!/\.txt$/i.test(f.name)) continue;
    const rel = f.webkitRelativePath || f._relPath || '';
    const parts = rel.split('/');
    const key = parts.length > 1 ? parts[parts.length - 2] : 'Archivos sueltos';
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(f);
  }
  for (const list of groups.values()) list.sort((a, b) => a.name.localeCompare(b.name));
  return groups;
}

// patientLevelVoting.m usa mode(): en empate gana la primera categoria (Healthy)
function vote(preds) {
  const c = [0, 0];
  preds.forEach(p => c[p]++);
  return c[1] > c[0] ? 1 : 0;
}

function drawThumb(canvas, tensor) {
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  for (let k = 0; k < tensor.length; k++) {
    const t = tensor[k];
    // mapa de color tipo "hot"
    img.data[4 * k] = Math.min(255, 3 * t * 255);
    img.data[4 * k + 1] = Math.min(255, Math.max(0, 3 * t - 1) * 255);
    img.data[4 * k + 2] = Math.min(255, Math.max(0, 3 * t - 2) * 255);
    img.data[4 * k + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

async function analyze(files) {
  const groups = groupByPatient(files);
  if (!groups.size) { setStatus('No se encontraron archivos .txt.', true); return; }
  resultsEl.innerHTML = '';
  const session = await getSession();
  const total = [...groups.values()].reduce((a, l) => a + l.length, 0);
  let done = 0;
  const summary = [];

  for (const [patient, list] of groups) {
    const card = document.createElement('section');
    card.className = 'patient';
    card.innerHTML = `<header><h2></h2><span class="badge pending">Analizando…</span></header>
      <div class="bar"><span class="h"></span><span class="s"></span></div>
      <details><summary>Detalle por imagen</summary><table><thead><tr><th>Imagen</th><th>P(Sick)</th><th>Predicción</th></tr></thead><tbody></tbody></table></details>`;
    card.querySelector('h2').textContent = patient;
    const thumb = document.createElement('canvas'); thumb.width = W; thumb.height = H; thumb.className = 'thumb';
    card.querySelector('header').after(thumb);
    resultsEl.append(card);
    const tbody = card.querySelector('tbody');
    const preds = [], probs = [];

    for (const f of list) {
      setStatus(`Procesando ${++done} de ${total}: ${f.name}`);
      const tr = tbody.insertRow();
      tr.insertCell().textContent = f.name;
      try {
        const img = parseTemperatureTxt(await f.text());
        const x = toInputTensor(img, H, W);
        if (preds.length === 0) drawThumb(thumb, x);
        const out = await session.run({ input: new ort.Tensor('float32', x, [1, 1, H, W]) });
        const p = out.softmax.data;
        const pred = p[1] > p[0] ? 1 : 0;
        preds.push(pred); probs.push(p[1]);
        tr.insertCell().textContent = (p[1] * 100).toFixed(1) + ' %';
        tr.insertCell().textContent = CLASSES[pred];
        tr.className = pred ? 'sick' : 'healthy';
      } catch (e) {
        tr.insertCell().textContent = '—';
        tr.insertCell().textContent = 'Error: ' + e.message;
      }
      await new Promise(r => setTimeout(r)); // deja respirar a la interfaz
    }

    const nSick = preds.filter(Boolean).length, n = preds.length;
    const badge = card.querySelector('.badge');
    if (!n) { badge.textContent = 'Sin imágenes válidas'; badge.className = 'badge'; continue; }
    const cls = vote(preds);
    badge.textContent = CLASSES[cls];
    badge.className = 'badge ' + (cls ? 'sick' : 'healthy');
    card.querySelector('.bar .h').style.flex = n - nSick;
    card.querySelector('.bar .s').style.flex = nSick;
    const meanP = probs.reduce((a, b) => a + b, 0) / n;
    const info = document.createElement('p');
    info.className = 'votes';
    info.textContent = `Votos: ${n - nSick} Healthy · ${nSick} Sick (de ${n} imágenes). Probabilidad media de Sick: ${(meanP * 100).toFixed(1)} %`;
    card.querySelector('.bar').after(info);
    summary.push({ patient, result: CLASSES[cls], healthyVotes: n - nSick, sickVotes: nSick, images: n, meanProbSick: meanP });
  }
  setStatus(`Listo: ${groups.size} paciente(s), ${total} imagen(es).`);
  // Para integracion (modo "plugin"): avisa a la pagina contenedora si esta en un iframe
  window.parent?.postMessage({ type: 'cnntermografia:result', summary }, '*');
  window.__lastSummary = summary;
}

// Entrada: selector de archivos, selector de carpeta y arrastrar/soltar
$('#files').addEventListener('change', e => analyze([...e.target.files]));
$('#folder').addEventListener('change', e => analyze([...e.target.files]));

async function walk(entry, path = '') {
  if (entry.isFile) {
    const f = await new Promise((res, rej) => entry.file(res, rej));
    f._relPath = path + entry.name;
    return [f];
  }
  const reader = entry.createReader(); const out = [];
  let batch;
  do {
    batch = await new Promise((res, rej) => reader.readEntries(res, rej));
    for (const e of batch) out.push(...await walk(e, path + entry.name + '/'));
  } while (batch.length);
  return out;
}

const drop = $('#drop');
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, () => drop.classList.remove('over')));
drop.addEventListener('drop', async e => {
  e.preventDefault();
  const entries = [...e.dataTransfer.items].map(i => i.webkitGetAsEntry?.()).filter(Boolean);
  const files = entries.length ? (await Promise.all(entries.map(en => walk(en)))).flat() : [...e.dataTransfer.files];
  analyze(files);
});
