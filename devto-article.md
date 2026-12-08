---
title: "Build a Free, Zero-Backend RAG App in the Browser with JavaScript, Transformers.js, and GitHub Pages"
published: true
description: "Step-by-step guide to building a 100% client-side Retrieval-Augmented Generation (RAG) web app using Transformers.js, Web Workers, Hybrid Search, and automated CI/CD deployment to GitHub Pages."
tags: ai, javascript, rag, webdev
---

Most Retrieval-Augmented Generation (RAG) tutorials start the same way: sign up for an LLM API key, spin up a paid vector database, deploy a Python backend, and monitor token billing.

What if you could build a **real, working RAG application** that runs **100% inside the browser**—with **zero backend servers, zero API keys, full document privacy, and automated CI/CD deployment** for free?

In this article, I walk through how I built **BrowserRAG Studio**, a client-side RAG application powered by **JavaScript**, **Transformers.js**, **Web Workers**, and **GitHub Actions + GitHub Pages**.

> **Quick Links**
> - **Source Code (GitHub):** [GianfrancoArocutipa/browser-rag-studio](https://github.com/GianfrancoArocutipa/browser-rag-studio)
> - **Live Demo (GitHub Pages):** [BrowserRAG Studio](https://gianfrancoarocutipa.github.io/browser-rag-studio/)

---

## What Is Retrieval-Augmented Generation (RAG)?

Large Language Models (LLMs) are trained on static snapshots of data and can hallucinate when asked about private notes, recent documentation, or domain-specific manuals.

**RAG** solves this by decoupling **knowledge storage** from **language generation**:

1. **Ingestion (Indexing):** Split documents into overlapping chunks, compute dense vector embeddings for each chunk, and store them in an index.
2. **Retrieval:** Embed the user's question with the same model and find the top-K most relevant chunks using similarity search.
3. **Augmented Generation:** Inject those retrieved chunks into a grounded prompt so the model answers strictly based on verified evidence—with citations.

---

## Architecture: 100% Client-Side RAG

To keep the UI responsive while running neural networks in the browser, all model inference lives inside a dedicated **Web Worker** using `@huggingface/transformers` (Transformers.js v3) over **ONNX Runtime Web (WebAssembly)**.

```text
┌──────────────────────────────────────────────────────────────────────┐
│                         USER'S WEB BROWSER                           │
│                                                                      │
│  [1. Upload / Paste Docs] ──► Sentence-Aware Chunker (overlap)       │
│                                      │                               │
│                                      ▼                               │
│  [Web Worker: Transformers.js] ◄── Xenova/all-MiniLM-L6-v2 (q8)      │
│          │                           (384-dim dense embeddings)      │
│          ▼                                                           │
│  [In-Memory VectorStore] ──► Hybrid Search:                          │
│                              78% Cosine Similarity + 22% Lexical     │
│                                      │                               │
│                                      ▼                               │
│  [Grounded Prompt Builder] ──► Top-K Context + User Question         │
│                                      │                               │
│                      ┌───────────────┴───────────────┐               │
│                      ▼                               ▼               │
│         [Local LLM Mode]                  [Instant Extractive Mode]  │
│      Xenova/flan-t5-small (q8)            Zero extra download        │
│      On-device text generation            Deterministic citations    │
└──────────────────────────────────────────────────────────────────────┘
```

### Why This Stack Works So Well
- **Zero Cost:** Static HTML/JS/CSS hosted for free on GitHub Pages.
- **Privacy by Design:** Uploaded `.txt` and `.md` files never leave the user's device.
- **Browser Caching:** Quantized 8-bit ONNX weights (`Xenova/all-MiniLM-L6-v2` ~23 MB and `Xenova/flan-t5-small` ~77 MB) are downloaded once from Hugging Face Hub and cached automatically via the browser's Cache API.
- **Graceful Fallback:** Users can switch between **Instant Extractive Mode** and **Local LLM Mode (Flan-T5-Small)** at any time.

---

## Project Structure

```text
browser-rag-studio/
├── .github/
│   └── workflows/
│       └── deploy.yml          # Automated CI/CD: test -> build -> deploy
├── index.html                  # App layout & pipeline inspector UI
├── package.json                # Vite + @huggingface/transformers + node --test
├── vite.config.js              # Relative base './' for GitHub Pages
├── src/
│   ├── main.js                 # UI controller & Web Worker bridge
│   ├── styles.css              # Responsive dark UI
│   ├── data/
│   │   └── sampleDocs.js       # Built-in sample knowledge base
│   └── rag/
│       ├── chunker.js          # Sentence-aware overlapping text chunker
│       ├── vectorStore.js      # Cosine similarity + lexical hybrid retrieval
│       ├── promptBuilder.js    # Grounded RAG prompt + extractive fallback
│       └── worker.js           # Transformers.js Web Worker
└── tests/
    └── rag.test.js             # Automated unit tests
```

---

## Step-by-Step Implementation

### 1. Sentence-Aware Overlapping Chunker (`src/rag/chunker.js`)

Cutting text blindly every *N* characters often breaks sentences mid-thought and harms embedding quality. Instead, we split paragraphs into sentences and pack them into chunks up to `chunkSize` (default `420` characters) while carrying trailing sentences forward as an `overlap` window (`80` characters):

```javascript
export function chunkDocument(doc, options = {}) {
  const chunkSize = Math.max(120, Number(options.chunkSize ?? 420));
  const overlap = Math.min(Math.floor(chunkSize * 0.45), Math.max(0, Number(options.overlap ?? 80)));

  const rawSentences = splitIntoSentences(doc.content);
  const units = rawSentences.flatMap((s) => splitLongSegment(s, chunkSize));
  const chunks = [];
  let buffer = [];
  let bufferLen = 0;

  const flushChunk = () => {
    const text = buffer.join(' ').trim();
    if (!text) return;
    chunks.push({
      id: `${doc.id}::chunk-${chunks.length}`,
      docId: doc.id,
      docTitle: doc.title,
      index: chunks.length,
      text,
      charCount: text.length
    });
  };

  for (const unit of units) {
    const projectedLen = bufferLen === 0 ? unit.length : bufferLen + 1 + unit.length;
    if (projectedLen > chunkSize && buffer.length > 0) {
      flushChunk();
      // Carry trailing sentences within the overlap budget
      const carry = [];
      let carryLen = 0;
      for (let i = buffer.length - 1; i >= 0; i -= 1) {
        const candidate = buffer[i];
        const nextLen = carryLen === 0 ? candidate.length : carryLen + 1 + candidate.length;
        if (nextLen <= overlap) {
          carry.unshift(candidate);
          carryLen = nextLen;
        } else {
          break;
        }
      }
      buffer = carry;
      bufferLen = carryLen;
    }
    buffer.push(unit);
    bufferLen = bufferLen === 0 ? unit.length : bufferLen + 1 + unit.length;
  }

  flushChunk();
  return chunks;
}
```

### 2. Running Embeddings & Generation in a Web Worker (`src/rag/worker.js`)

Running ONNX models on the main UI thread would freeze buttons and animations. Placing **Transformers.js** inside a dedicated ES-module Web Worker keeps the interface fluid and streams download progress bars directly back to the page:

```javascript
import { pipeline, env } from '@huggingface/transformers';

env.allowLocalModels = false;
env.useBrowserCache = true;

const EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2';
const GENERATOR_MODEL = 'Xenova/flan-t5-small';

let embedderPromise = null;
let generatorPromise = null;

async function getEmbedder() {
  if (!embedderPromise) {
    embedderPromise = pipeline('feature-extraction', EMBEDDING_MODEL, {
      dtype: 'q8',
      progress_callback: createProgressCallback('embedder')
    });
  }
  return embedderPromise;
}

async function getGenerator() {
  if (!generatorPromise) {
    generatorPromise = pipeline('text2text-generation', GENERATOR_MODEL, {
      dtype: 'q8',
      progress_callback: createProgressCallback('generator')
    });
  }
  return generatorPromise;
}
```

Each chunk and query is embedded using mean pooling and L2 normalization (`{ pooling: 'mean', normalize: true }`), returning a 384-dimensional vector.

### 3. Hybrid Vector Store: Semantic + Lexical Retrieval (`src/rag/vectorStore.js`)

Dense embeddings excel at synonyms and paraphrasing, while lexical matching excels at exact acronyms, version numbers, or filenames (like `deploy.yml` or `ONNX`). Combining both gives noticeably cleaner top-K rankings:

```javascript
export function cosineSimilarity(vecA, vecB) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i += 1) {
    dot += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecB[i] * vecB[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}
```

Inside `VectorStore.search()`, we score every chunk with:

```text
HybridScore = 0.78 * SemanticScore + 0.22 * LexicalScore
```

In the UI, every retrieved chunk displays its **Hybrid %, Semantic %, and Keyword %** scores alongside highlighted matching terms, making the retrieval stage completely transparent.

### 4. Grounded Prompting (`src/rag/promptBuilder.js`)

Because compact seq2seq models like `flan-t5-small` have a 512-token input window, our prompt builder packs the top-ranked passages cleanly within a character budget and explicitly instructs the model to answer only from the supplied context:

```javascript
export function buildRagPrompt(question, chunks, maxContextChars = 1300) {
  const contextParts = [];
  let usedChars = 0;

  for (let i = 0; i < chunks.length; i += 1) {
    const header = `[${i + 1}] (${chunks[i].docTitle}): `;
    const remaining = maxContextChars - usedChars - header.length;
    if (remaining < 80) break;

    const snippet =
      chunks[i].text.length > remaining
        ? `${chunks[i].text.slice(0, remaining - 3).trim()}...`
        : chunks[i].text;

    contextParts.push(`${header}${snippet}`);
    usedChars += header.length + snippet.length + 1;
  }

  return [
    'Answer the question clearly and concisely using only the context below. If the answer is not present in the context, reply that the documents do not contain that information.',
    '',
    'Context:',
    contextParts.join('\n'),
    '',
    `Question: ${question.trim()}`,
    'Answer:'
  ].join('\n');
}
```

---

## Automated Testing & CI/CD Deployment to GitHub Pages

Before any code reaches production, our pipeline validates the chunker, cosine similarity math, hybrid ranking, and prompt builder using Node's built-in test runner (`node --test`).

Configuring `base: './'` inside `vite.config.js` ensures all asset and Web Worker paths resolve cleanly under any GitHub Pages subpath (`https://<user>.github.io/<repo>/`).

Here is the complete `.github/workflows/deploy.yml` workflow:

```yaml
name: Test, Build, and Deploy BrowserRAG to GitHub Pages

on:
  push:
    branches:
      - main
  workflow_dispatch:

permissions:
  contents: read
  pages: write
  id-token: write

concurrency:
  group: pages
  cancel-in-progress: false

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: 22
          cache: npm
      - run: npm ci
      - run: npm test
      - run: npm run build
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: ./dist

  deploy:
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    runs-on: ubuntu-latest
    needs: build
    steps:
      - id: deployment
        uses: actions/deploy-pages@v4
```

Every `git push origin main` automatically:
1. Installs dependencies deterministically with `npm ci`.
2. Runs the full RAG unit test suite (`npm test`).
3. Builds the production bundle with Vite (`npm run build`).
4. Publishes `dist/` to **GitHub Pages** over HTTPS.

---

## Running Locally

```bash
git clone https://github.com/GianfrancoArocutipa/browser-rag-studio.git
cd browser-rag-studio
npm install
npm test
npm run dev
```

Open the local URL shown by Vite, click **Load Sample Docs** (or upload your own `.txt`/`.md` notes), and start asking questions!

---

## Limitations & Next Steps

Running everything client-side comes with real trade-offs worth understanding:
- **First-load model download:** The initial visit downloads ~23 MB for embeddings (and ~77 MB if you enable `Flan-T5-Small`), though the browser caches both for future visits.
- **Compact context window:** Small browser models are great for focused Q&A over documentation, not massive 100-page synthesis.

Great next enhancements to explore:
- Persisting indexed embeddings in **IndexedDB** so large knowledge bases survive page reloads.
- Adding **PDF.js** to parse uploaded PDFs directly in the browser.
- Enabling **WebGPU** acceleration for larger quantized models (such as SmolLM2 or Phi-3.5-mini).

---

## Conclusion

You do not need an expensive cloud stack to experiment with—or ship—a genuine **Retrieval-Augmented Generation** system. With **JavaScript**, **Transformers.js**, **Web Workers**, and **GitHub Actions + GitHub Pages**, you get a private, zero-cost, automatically deployed RAG application straight in the browser.

If you found this helpful, check out the repository and try uploading your own study notes in the live demo!
