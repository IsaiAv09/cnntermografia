const strings = {
  es: {
    eyebrow: 'Visión computacional médica',
    title: 'Análisis de termografías de mama',
    lead: 'Sube las matrices de temperatura (.txt) de uno o varios pacientes. Cada carpeta se trata como un paciente y el resultado se decide por votación mayoritaria de sus imágenes.',
    dropTitle: 'Arrastra aquí las carpetas de los pacientes',
    dropHint: 'o selecciónalas desde tu equipo',
    pickFolder: 'Elegir carpeta',
    pickFiles: 'Elegir archivos .txt',
    privacy: 'Los archivos se procesan en tu navegador y no se envían a ningún servidor.',
    loading: 'Cargando modelo…',
    ready: 'Modelo listo.',
    loadError: 'No se pudo cargar el modelo: ',
    noTxt: 'No se encontraron archivos .txt.',
    processing: (i, n, name) => `Procesando ${i} de ${n}: ${name}`,
    done: (p, n) => `Listo: ${p} paciente(s), ${n} imagen(es).`,
    analyzing: 'Analizando…',
    noValid: 'Sin imágenes válidas',
    looseFiles: 'Archivos sueltos',
    details: 'Detalle por imagen',
    colImage: 'Imagen',
    colProb: 'P(Sick)',
    colPred: 'Predicción',
    votes: (h, s, n) => `${h} Healthy · ${s} Sick de ${n} imágenes`,
    meanProb: 'Probabilidad media de Sick',
    error: 'Error',
    howTitle: 'Cómo funciona',
    how1: 'Se lee cada matriz de temperatura y se redimensiona a 640 × 480.',
    how2: 'Se normaliza cada imagen entre 0 y 1.',
    how3: 'Una CNN con mecanismos de atención clasifica cada imagen.',
    how4: 'El paciente se clasifica por mayoría de votos.',
    disclaimer: 'Herramienta de investigación académica. El resultado no es un diagnóstico médico y no sustituye la valoración de un especialista.',
    theme: 'Cambiar tema',
  },
  en: {
    eyebrow: 'Medical computer vision',
    title: 'Breast thermography analysis',
    lead: 'Upload the temperature matrices (.txt) of one or more patients. Each folder is treated as one patient and the result is decided by majority vote over its images.',
    dropTitle: 'Drop patient folders here',
    dropHint: 'or pick them from your computer',
    pickFolder: 'Choose folder',
    pickFiles: 'Choose .txt files',
    privacy: 'Files are processed in your browser and are never sent to a server.',
    loading: 'Loading model…',
    ready: 'Model ready.',
    loadError: 'Could not load the model: ',
    noTxt: 'No .txt files found.',
    processing: (i, n, name) => `Processing ${i} of ${n}: ${name}`,
    done: (p, n) => `Done: ${p} patient(s), ${n} image(s).`,
    analyzing: 'Analyzing…',
    noValid: 'No valid images',
    looseFiles: 'Loose files',
    details: 'Per-image details',
    colImage: 'Image',
    colProb: 'P(Sick)',
    colPred: 'Prediction',
    votes: (h, s, n) => `${h} Healthy · ${s} Sick out of ${n} images`,
    meanProb: 'Mean Sick probability',
    error: 'Error',
    howTitle: 'How it works',
    how1: 'Each temperature matrix is read and resized to 640 × 480.',
    how2: 'Each image is normalized to the 0–1 range.',
    how3: 'A CNN with attention blocks classifies every image.',
    how4: 'The patient is labeled by majority vote.',
    disclaimer: 'Academic research tool. The result is not a medical diagnosis and does not replace an assessment by a specialist.',
    theme: 'Toggle theme',
  },
};

const params = new URLSearchParams(location.search);
let lang = params.get('lang') || localStorage.getItem('lang') || (navigator.language.startsWith('es') ? 'es' : 'en');
if (!strings[lang]) lang = 'es';
const listeners = [];

export function t(key, ...args) {
  const v = strings[lang][key];
  return typeof v === 'function' ? v(...args) : v;
}

export function getLang() { return lang; }

export function onLangChange(fn) { listeners.push(fn); }

export function setLang(next) {
  if (!strings[next]) return;
  lang = next;
  localStorage.setItem('lang', lang);
  document.documentElement.lang = lang;
  document.querySelectorAll('[data-i18n]').forEach(el => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll('[data-i18n-title]').forEach(el => { el.title = t(el.dataset.i18nTitle); });
  document.querySelectorAll('.lang button').forEach(b => b.classList.toggle('active', b.dataset.lang === lang));
  listeners.forEach(fn => fn(lang));
}
