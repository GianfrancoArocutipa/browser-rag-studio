# BrowserRAG Studio ⚡

A **100% client-side Retrieval-Augmented Generation (RAG)** web application built with **JavaScript**, **Transformers.js**, **Web Workers**, and **Vite**, featuring automated unit testing and CI/CD deployment to **GitHub Pages**.

- **Zero backend servers** — runs entirely inside the browser
- **Zero API keys** — uses open quantized ONNX models cached locally via the browser Cache API
- **Privacy-first** — your `.txt` / `.md` documents never leave your device
- **Hybrid Retrieval** — blends dense cosine similarity (`Xenova/all-MiniLM-L6-v2`) with lexical keyword scoring
- **Dual Generation Modes** — Instant Extractive synthesis with citations or on-device LLM generation (`Xenova/flan-t5-small`)
- **Automated CI/CD** — GitHub Actions runs tests, builds with Vite, and deploys to GitHub Pages on every push to `main`

---

## Project Structure

```text
.
├── .github/workflows/deploy.yml   # Automated CI/CD pipeline (test -> build -> deploy)
├── index.html                     # Semantic HTML5 shell
├── package.json                   # Dependencies and scripts
├── vite.config.js                 # Relative base ('./') for GitHub Pages
├── devto-article.md               # Ready-to-publish Dev.to article (English)
├── src/
│   ├── main.js                    # UI state & Web Worker controller
│   ├── styles.css                 # Responsive dark UI
│   ├── data/sampleDocs.js         # Built-in sample knowledge base
│   └── rag/
│       ├── chunker.js             # Sentence-aware overlapping text chunker
│       ├── vectorStore.js         # Cosine similarity + lexical hybrid vector store
│       ├── promptBuilder.js       # Grounded prompt builder + extractive fallback
│       └── worker.js              # Transformers.js Web Worker
└── tests/
    └── rag.test.js                # Node built-in unit tests
```

---

## Local Development

```bash
npm install
npm test
npm run dev
```

Build for production:

```bash
npm run build
npm run preview
```

---

## Automated Deployment to GitHub Pages

- **Repository:** https://github.com/GianfrancoArocutipa/browser-rag-studio
- **Live Demo:** https://gianfrancoarocutipa.github.io/browser-rag-studio/

To enable GitHub Pages in this repository:

1. Open **Settings → Pages** in GitHub.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Every push to `main` triggers `.github/workflows/deploy.yml`, which runs `npm test`, builds `dist/`, and publishes automatically to GitHub Pages.
