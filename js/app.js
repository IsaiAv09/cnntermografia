import { parseTemperatureTxt, toInputTensor } from './preprocess.js';
import { t, getLang, setLang, onLangChange } from './i18n.js';

const CLASSES = ['Healthy', 'Sick'];
const H = 640, W = 480;
const MODEL_URL = new URL('../model/modelo.onnx', import.meta.url).href;

ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? navigator.hardwareConcurrency : 1;

const $ = sel => document.querySelector(sel);
const statusEl = $('#status');
const resultsEl = $('#results');

let status = { key: 'loading', args: [] };
let patients = [];
let session;

function setStatus(key, ...args) {
  status = { key, args };
  statusEl.textContent = key === 'loadError' ? t(key) + args[0] : t(key, ...args);
  statusEl.classList.toggle('error', key === 'loadError' || key === 'noTxt');
}

// ---------- Tema ----------

const params = new URLSearchParams(location.search);
let theme = params.get('theme') || localStorage.getItem('theme')
  || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');

function applyTheme(next) {
  theme = next;
  document.documentElement.dataset.theme = theme;
  localStorage.setItem('theme', theme);
}

// La pagina contenedora puede sincronizar idioma y tema:
// iframe.contentWindow.postMessage({ type: 'cnntermografia:settings', lang: 'en', theme: 'light' }, '*')
window.addEventListener('message', ({ data }) => {
  if (data?.type !== 'cnntermografia:settings') return;
  if (data.lang) setLang(data.lang);
  if (data.theme) applyTheme(data.theme);
});

if (params.get('controls') === '0') $('.controls').hidden = true;

$('#theme-toggle').addEventListener('click', () => applyTheme(theme === 'dark' ? 'light' : 'dark'));
document.querySelectorAll('.lang button').forEach(b => b.addEventListener('click', () => setLang(b.dataset.lang)));
onLangChange(() => { setStatus(status.key, ...status.args); patients.forEach(renderPatient); });

// ---------- Modelo ----------

async function loadModel() {
  try {
    session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] });
    setStatus('ready');
  } catch (err) {
    setStatus('loadError', err.message);
  }
}

async function predict(tensor) {
  const out = await session.run({ input: new ort.Tensor('float32', tensor, [1, 1, H, W]) });
  return out.softmax.data[1];
}

// ---------- Agrupacion y votacion ----------

// Un paciente = una carpeta. Los archivos sin carpeta van juntos.
function groupByPatient(files) {
  const groups = new Map();
  for (const file of files) {
    if (!/\.txt$/i.test(file.name)) continue;
    const parts = (file.webkitRelativePath || file.relPath || '').split('/');
    const key = parts.length > 1 ? parts.at(-2) : null;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(file);
  }
  groups.forEach(list => list.sort((a, b) => a.name.localeCompare(b.name)));
  return groups;
}

// Igual que mode() en MATLAB: en empate gana la primera clase (Healthy).
const majority = preds => (preds.filter(Boolean).length > preds.length / 2 ? 1 : 0);

// ---------- Render ----------

function heatmap(canvas, tensor) {
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  for (let k = 0; k < tensor.length; k++) {
    const v = tensor[k];
    img.data[4 * k] = 255 * Math.min(1, 3 * v);
    img.data[4 * k + 1] = 255 * Math.min(1, Math.max(0, 3 * v - 1));
    img.data[4 * k + 2] = 255 * Math.min(1, Math.max(0, 3 * v - 2));
    img.data[4 * k + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function createCard(patient) {
  const card = document.createElement('article');
  card.className = 'card patient';
  card.innerHTML = `
    <canvas class="thumb" width="${W}" height="${H}"></canvas>
    <div class="body">
      <header><h3></h3><span class="badge"></span></header>
      <div class="bar"><span class="h"></span><span class="s"></span></div>
      <p class="votes"></p>
      <details>
        <summary></summary>
        <table><thead><tr><th></th><th></th><th></th></tr></thead><tbody></tbody></table>
      </details>
    </div>`;
  resultsEl.append(card);
  patient.card = card;
}

function renderPatient(p) {
  const card = p.card;
  const valid = p.images.filter(img => img.prob != null);
  const nSick = valid.filter(img => img.prob > 0.5).length;
  const n = valid.length;

  card.querySelector('h3').textContent = p.name ?? t('looseFiles');

  const badge = card.querySelector('.badge');
  if (!p.finished) { badge.textContent = t('analyzing'); badge.className = 'badge'; }
  else if (!n) { badge.textContent = t('noValid'); badge.className = 'badge'; }
  else {
    const cls = majority(valid.map(img => img.prob > 0.5));
    badge.textContent = CLASSES[cls];
    badge.className = 'badge ' + CLASSES[cls].toLowerCase();
  }

  card.querySelector('.bar .h').style.flexGrow = n - nSick;
  card.querySelector('.bar .s').style.flexGrow = nSick;

  const mean = n ? valid.reduce((acc, img) => acc + img.prob, 0) / n : 0;
  card.querySelector('.votes').innerHTML = n
    ? `${t('votes', n - nSick, nSick, n)}<br>${t('meanProb')}: <strong>${(mean * 100).toFixed(1)} %</strong>`
    : '';

  card.querySelector('summary').textContent = t('details');
  const th = card.querySelectorAll('th');
  [th[0].textContent, th[1].textContent, th[2].textContent] = [t('colImage'), t('colProb'), t('colPred')];

  const tbody = card.querySelector('tbody');
  tbody.replaceChildren(...p.images.map(img => {
    const tr = document.createElement('tr');
    const cells = img.prob == null
      ? [img.file, '—', `${t('error')}: ${img.error}`]
      : [img.file, `${(img.prob * 100).toFixed(1)} %`, CLASSES[+(img.prob > 0.5)]];
    if (img.prob != null) tr.className = img.prob > 0.5 ? 'sick' : 'healthy';
    cells.forEach(text => { tr.insertCell().textContent = text; });
    return tr;
  }));
}

// ---------- Flujo principal ----------

async function analyze(files) {
  const groups = groupByPatient(files);
  if (!groups.size) return setStatus('noTxt');
  if (!session) await loadModel();

  resultsEl.replaceChildren();
  patients = [...groups].map(([name, list]) => ({ name, list, images: [], finished: false }));
  const total = files.filter(f => /\.txt$/i.test(f.name)).length;
  let count = 0;

  for (const p of patients) {
    createCard(p);
    renderPatient(p);
    for (const file of p.list) {
      setStatus('processing', ++count, total, file.name);
      try {
        const tensor = toInputTensor(parseTemperatureTxt(await file.text()), H, W);
        if (!p.images.length) heatmap(p.card.querySelector('.thumb'), tensor);
        p.images.push({ file: file.name, prob: await predict(tensor) });
      } catch (err) {
        p.images.push({ file: file.name, prob: null, error: err.message });
      }
      renderPatient(p);
      await new Promise(requestAnimationFrame);
    }
    p.finished = true;
    renderPatient(p);
  }

  setStatus('done', patients.length, total);

  const summary = patients.map(p => {
    const probs = p.images.filter(i => i.prob != null).map(i => i.prob);
    const sick = probs.filter(x => x > 0.5).length;
    return {
      patient: p.name,
      result: probs.length ? CLASSES[majority(probs.map(x => x > 0.5))] : null,
      healthyVotes: probs.length - sick,
      sickVotes: sick,
      meanProbSick: probs.length ? probs.reduce((a, b) => a + b, 0) / probs.length : null,
    };
  });
  window.lastSummary = summary;
  if (window.parent !== window) window.parent.postMessage({ type: 'cnntermografia:result', summary }, '*');
}

// ---------- Entrada de archivos ----------

async function readEntry(entry, path = '') {
  if (entry.isFile) {
    const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
    file.relPath = path + entry.name;
    return [file];
  }
  const reader = entry.createReader();
  const files = [];
  for (;;) {
    const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) break;
    for (const child of batch) files.push(...await readEntry(child, `${path}${entry.name}/`));
  }
  return files;
}

$('#files').addEventListener('change', e => analyze([...e.target.files]));
$('#folder').addEventListener('change', e => analyze([...e.target.files]));

const dropzone = $('#dropzone');
['dragenter', 'dragover'].forEach(type => dropzone.addEventListener(type, e => {
  e.preventDefault();
  dropzone.classList.add('over');
}));
['dragleave', 'drop'].forEach(type => dropzone.addEventListener(type, () => dropzone.classList.remove('over')));
dropzone.addEventListener('drop', async e => {
  e.preventDefault();
  const entries = [...e.dataTransfer.items].map(item => item.webkitGetAsEntry?.()).filter(Boolean);
  const files = entries.length
    ? (await Promise.all(entries.map(entry => readEntry(entry)))).flat()
    : [...e.dataTransfer.files];
  analyze(files);
});

applyTheme(theme);
setLang(getLang());
setStatus('loading');
loadModel();
