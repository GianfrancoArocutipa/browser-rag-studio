import { chunkDocument } from './rag/chunker.js';
import { VectorStore, tokenize } from './rag/vectorStore.js';
import { buildRagPrompt, synthesizeExtractiveAnswer } from './rag/promptBuilder.js';
import { SAMPLE_DOCUMENTS, SUGGESTED_QUESTIONS } from './data/sampleDocs.js';

// ---- Application State ----
const store = new VectorStore();
const documents = new Map(); // docId -> { id, title, content, chunkCount }
let generationMode = 'extractive'; // 'extractive' | 'llm'
let embedderReady = false;
let embedderFailed = false;
let isBusy = false;

// ---- Worker Bridge ----
const worker = new Worker(new URL('./rag/worker.js', import.meta.url), { type: 'module' });
let requestSeq = 0;
const pendingRequests = new Map();

worker.addEventListener('message', (event) => {
  const data = event.data || {};

  if (data.type === 'progress') {
    const labelPrefix =
      data.stage === 'embedder' ? 'Loading Embedding Model (MiniLM)' : 'Loading Local LLM (Flan-T5)';
    const fileSuffix = data.file ? ` · ${data.file}` : '';
    const pct = data.progress ?? 0;
    showProgress(`${labelPrefix}${fileSuffix}`, pct);
    return;
  }

  if (data.type === 'index-progress') {
    const pct = Math.round((data.current / Math.max(1, data.total)) * 100);
    showProgress(`Generating embeddings (${data.current}/${data.total} chunks)...`, pct);
    return;
  }

  if (data.id && pendingRequests.has(data.id)) {
    const { resolve, reject } = pendingRequests.get(data.id);
    pendingRequests.delete(data.id);
    if (data.ok) {
      resolve(data.result);
    } else {
      reject(new Error(data.error || 'Worker request failed'));
    }
  }
});

function callWorker(type, payload = {}) {
  return new Promise((resolve, reject) => {
    const id = ++requestSeq;
    pendingRequests.set(id, { resolve, reject });
    worker.postMessage({ id, type, payload });
  });
}

// ---- DOM References ----
const embedderBadge = document.getElementById('embedderBadge');
const indexBadge = document.getElementById('indexBadge');
const progressBanner = document.getElementById('progressBanner');
const progressLabel = document.getElementById('progressLabel');
const progressPercent = document.getElementById('progressPercent');
const progressFill = document.getElementById('progressFill');

const loadSamplesBtn = document.getElementById('loadSamplesBtn');
const fileInput = document.getElementById('fileInput');
const clearDocsBtn = document.getElementById('clearDocsBtn');
const addDocForm = document.getElementById('addDocForm');
const docTitleInput = document.getElementById('docTitleInput');
const docContentInput = document.getElementById('docContentInput');
const chunkSizeInput = document.getElementById('chunkSizeInput');
const overlapInput = document.getElementById('overlapInput');
const topKInput = document.getElementById('topKInput');
const docList = document.getElementById('docList');

const modeExtractiveBtn = document.getElementById('modeExtractiveBtn');
const modeLlmBtn = document.getElementById('modeLlmBtn');
const queryForm = document.getElementById('queryForm');
const queryInput = document.getElementById('queryInput');
const askBtn = document.getElementById('askBtn');
const suggestedQuestionsEl = document.getElementById('suggestedQuestions');

const answerCard = document.getElementById('answerCard');
const answerMeta = document.getElementById('answerMeta');
const answerText = document.getElementById('answerText');
const promptPreview = document.getElementById('promptPreview');
const retrievalStats = document.getElementById('retrievalStats');
const resultsList = document.getElementById('resultsList');

// ---- UI Helpers ----
function showProgress(label, percent) {
  progressBanner.classList.remove('hidden');
  progressLabel.textContent = label;
  const clamped = Math.max(0, Math.min(100, Number(percent) || 0));
  progressPercent.textContent = `${clamped}%`;
  progressFill.style.width = `${clamped}%`;
}

function hideProgress() {
  progressBanner.classList.add('hidden');
}

function setEmbedderBadge(state, text) {
  embedderBadge.className = `badge badge-${state}`;
  embedderBadge.textContent = text;
}

function updateIndexBadge() {
  const docCount = documents.size;
  const chunkCount = store.size;
  indexBadge.textContent = `${docCount} ${docCount === 1 ? 'doc' : 'docs'} · ${chunkCount} ${
    chunkCount === 1 ? 'chunk' : 'chunks'
  }`;
}

function setBusy(busy) {
  isBusy = busy;
  loadSamplesBtn.disabled = busy;
  clearDocsBtn.disabled = busy;
  askBtn.disabled = busy;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function highlightQueryTerms(text, query) {
  const safeText = escapeHtml(text);
  const terms = [...new Set(tokenize(query))].filter((t) => t.length >= 3);
  if (terms.length === 0) return safeText;

  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const pattern = new RegExp(`\\b(${escaped.join('|')})\\w*`, 'gi');
  return safeText.replace(pattern, '<mark>$&</mark>');
}

function renderDocumentList() {
  updateIndexBadge();
  if (documents.size === 0) {
    docList.innerHTML = `
      <li class="empty-state">
        No documents indexed yet. Click <strong>Load Sample Docs</strong> or upload a file to get started.
      </li>
    `;
    return;
  }

  docList.innerHTML = '';
  for (const doc of documents.values()) {
    const li = document.createElement('li');
    li.className = 'doc-item';
    li.innerHTML = `
      <div class="doc-info">
        <div class="doc-title" title="${escapeHtml(doc.title)}">${escapeHtml(doc.title)}</div>
        <div class="doc-meta">${doc.chunkCount} chunks · ${doc.content.length.toLocaleString()} chars</div>
      </div>
      <button class="remove-btn" type="button" title="Remove document" aria-label="Remove ${escapeHtml(
        doc.title
      )}">✕</button>
    `;

    li.querySelector('.remove-btn').addEventListener('click', () => {
      documents.delete(doc.id);
      store.removeDocument(doc.id);
      renderDocumentList();
    });
    docList.appendChild(li);
  }
}

function renderSuggestions() {
  suggestedQuestionsEl.innerHTML = '';
  SUGGESTED_QUESTIONS.forEach((question) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'suggestion-chip';
    btn.textContent = question;
    btn.addEventListener('click', () => {
      queryInput.value = question;
      if (documents.size > 0 && !isBusy) {
        handleQuery(question);
      }
    });
    suggestedQuestionsEl.appendChild(btn);
  });
}

function renderRetrievedChunks(chunks, query) {
  if (chunks.length === 0) {
    resultsList.innerHTML = `
      <div class="empty-state">
        No passages matched your query above the similarity threshold. Try adding more context or rephrasing.
      </div>
    `;
    return;
  }

  resultsList.innerHTML = '';
  chunks.forEach((chunk, index) => {
    const finalPct = Math.round(chunk.score * 100);
    const semPct = Math.round(chunk.semanticScore * 100);
    const lexPct = Math.round(chunk.lexicalScore * 100);

    const card = document.createElement('article');
    card.className = 'chunk-card';
    card.innerHTML = `
      <div class="chunk-header">
        <span class="chunk-source">[${index + 1}] ${escapeHtml(chunk.docTitle)} · Chunk #${
      chunk.index + 1
    }</span>
        <div class="chunk-scores">
          <span class="score-pill">Hybrid ${finalPct}%</span>
          <span class="score-pill subtle">Semantic ${semPct}%</span>
          <span class="score-pill subtle">Keyword ${lexPct}%</span>
        </div>
      </div>
      <div class="chunk-bar">
        <div class="chunk-bar-fill" style="width: ${Math.min(100, finalPct)}%"></div>
      </div>
      <p class="chunk-text">${highlightQueryTerms(chunk.text, query)}</p>
    `;
    resultsList.appendChild(card);
  });
}

// ---- Core RAG Operations ----
async function indexDocuments(rawDocs) {
  if (rawDocs.length === 0) return;
  setBusy(true);

  const chunkSize = Number(chunkSizeInput.value) || 420;
  const overlap = Number(overlapInput.value) || 80;

  try {
    const allChunks = [];
    for (const raw of rawDocs) {
      if (documents.has(raw.id)) {
        store.removeDocument(raw.id);
      }
      const chunks = chunkDocument(raw, { chunkSize, overlap });
      documents.set(raw.id, {
        id: raw.id,
        title: raw.title,
        content: raw.content,
        chunkCount: chunks.length
      });
      allChunks.push(...chunks);
    }

    let embeddings = null;
    try {
      setEmbedderBadge('loading', 'Embedder: Indexing...');
      const res = await callWorker('embed-batch', {
        texts: allChunks.map((c) => c.text)
      });
      embeddings = res.embeddings;
      embedderReady = true;
      embedderFailed = false;
      setEmbedderBadge('ready', 'Embedder: MiniLM Ready');
    } catch (err) {
      console.warn('Embedding model unavailable, falling back to lexical retrieval:', err);
      embedderFailed = true;
      setEmbedderBadge('error', 'Embedder: Lexical Fallback');
    }

    const entries = allChunks.map((chunk, i) => ({
      ...chunk,
      embedding: embeddings ? embeddings[i] : null
    }));

    store.addEntries(entries);
    renderDocumentList();
  } finally {
    hideProgress();
    setBusy(false);
  }
}

async function handleQuery(question) {
  const trimmed = question.trim();
  if (!trimmed) return;

  if (store.size === 0) {
    answerCard.classList.remove('hidden');
    answerMeta.textContent = 'No documents';
    answerText.textContent =
      'Your knowledge base is empty. Click "Load Sample Docs" or paste a document first.';
    promptPreview.textContent = '';
    return;
  }

  setBusy(true);
  const topK = Math.max(1, Math.min(8, Number(topKInput.value) || 4));
  const retrievalStart = performance.now();

  try {
    let queryEmbedding = null;
    if (!embedderFailed) {
      try {
        if (!embedderReady) {
          setEmbedderBadge('loading', 'Embedder: Loading...');
        }
        const res = await callWorker('embed-query', { text: trimmed });
        queryEmbedding = res.embedding;
        embedderReady = true;
        setEmbedderBadge('ready', 'Embedder: MiniLM Ready');
      } catch (err) {
        console.warn('Query embedding failed, using lexical scoring:', err);
        embedderFailed = true;
        setEmbedderBadge('error', 'Embedder: Lexical Fallback');
      }
    }

    const retrieved = store.search(trimmed, queryEmbedding, { topK, alpha: 0.78, minScore: 0.08 });
    const retrievalMs = Math.round(performance.now() - retrievalStart);

    retrievalStats.textContent = `Top ${retrieved.length} of ${store.size} chunks · ${retrievalMs} ms`;
    renderRetrievedChunks(retrieved, trimmed);

    const prompt = buildRagPrompt(trimmed, retrieved);
    promptPreview.textContent = prompt;
    answerCard.classList.remove('hidden');

    if (generationMode === 'llm' && retrieved.length > 0) {
      answerMeta.textContent = 'Generating locally with Flan-T5-Small...';
      answerText.textContent = 'Running on-device inference in Web Worker...';
      try {
        const gen = await callWorker('generate', { prompt, maxNewTokens: 160 });
        if (gen.text) {
          answerText.textContent = gen.text;
          answerMeta.textContent = `Flan-T5-Small · ${gen.elapsedMs} ms`;
        } else {
          const fallback = synthesizeExtractiveAnswer(trimmed, retrieved);
          answerText.textContent = fallback.answer;
          answerMeta.textContent = `Extractive Fallback · ${retrievalMs} ms`;
        }
      } catch (err) {
        console.warn('Local LLM generation failed, falling back to extractive synthesis:', err);
        const fallback = synthesizeExtractiveAnswer(trimmed, retrieved);
        answerText.textContent = fallback.answer;
        answerMeta.textContent = `Extractive Fallback (LLM unavailable)`;
      }
    } else {
      const synthesized = synthesizeExtractiveAnswer(trimmed, retrieved);
      answerText.textContent = synthesized.answer;
      answerMeta.textContent = `Instant Extractive · ${retrievalMs} ms`;
    }
  } finally {
    hideProgress();
    setBusy(false);
  }
}

// ---- Event Listeners ----
loadSamplesBtn.addEventListener('click', () => {
  indexDocuments(SAMPLE_DOCUMENTS);
});

clearDocsBtn.addEventListener('click', () => {
  documents.clear();
  store.clear();
  renderDocumentList();
  answerCard.classList.add('hidden');
  retrievalStats.textContent = '';
  resultsList.innerHTML = `
    <div class="empty-state">
      Ask a question to inspect cosine similarity scores, keyword matches, and retrieved passages.
    </div>
  `;
});

addDocForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const title = docTitleInput.value.trim();
  const content = docContentInput.value.trim();
  if (!title || !content) return;

  const doc = {
    id: `doc-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    title,
    content
  };

  docTitleInput.value = '';
  docContentInput.value = '';
  await indexDocuments([doc]);
});

fileInput.addEventListener('change', async (event) => {
  const files = Array.from(event.target.files || []);
  if (files.length === 0) return;

  const loaded = [];
  for (const file of files) {
    const content = await file.text();
    if (content.trim()) {
      loaded.push({
        id: `file-${Date.now()}-${file.name}`,
        title: file.name,
        content
      });
    }
  }
  fileInput.value = '';
  await indexDocuments(loaded);
});

function setGenerationMode(mode) {
  generationMode = mode;
  modeExtractiveBtn.classList.toggle('active', mode === 'extractive');
  modeLlmBtn.classList.toggle('active', mode === 'llm');
}

modeExtractiveBtn.addEventListener('click', () => setGenerationMode('extractive'));
modeLlmBtn.addEventListener('click', () => setGenerationMode('llm'));

queryForm.addEventListener('submit', (event) => {
  event.preventDefault();
  handleQuery(queryInput.value);
});

// ---- Boot ----
renderSuggestions();
renderDocumentList();
