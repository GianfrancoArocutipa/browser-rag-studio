/**
 * Built-in knowledge base packs so visitors can test the RAG pipeline
 * immediately in the live demo without uploading external files.
 */

export const SAMPLE_DOCUMENTS = [
  {
    id: 'doc-rag-architecture',
    title: 'RAG Architecture & Best Practices.md',
    content: `Retrieval-Augmented Generation (RAG) combines information retrieval with language generation so that an AI system answers questions using verified external documents instead of relying solely on memorized training weights.

A standard RAG pipeline has two main phases: ingestion and querying. During ingestion, documents are cleaned and split into smaller passages called chunks. Overlapping windows between chunks preserve context across sentence boundaries. Next, an embedding model converts each chunk into a dense numerical vector that represents its semantic meaning, and those vectors are stored in a vector index.

During querying, the user's question is embedded with the same model. A similarity search—typically cosine similarity—ranks the stored chunks and selects the top-K most relevant passages. Hybrid retrieval improves recall further by blending dense semantic similarity with lexical keyword matching.

Finally, the retrieved passages are injected into a structured prompt alongside the user's question. Grounding the language model in retrieved evidence dramatically reduces hallucinations, enables source citations, and lets teams update knowledge instantaneously without retraining the model.`
  },
  {
    id: 'doc-browser-ai',
    title: 'Client-Side AI with Transformers.js.md',
    content: `Running machine learning models directly inside the web browser eliminates backend GPU hosting costs, removes API key management, and protects user privacy because documents never leave the user's device.

Transformers.js executes ONNX models in the browser through ONNX Runtime Web using WebAssembly (WASM) or WebGPU acceleration. Lightweight 8-bit quantized models such as Xenova/all-MiniLM-L6-v2 produce 384-dimensional sentence embeddings in milliseconds on standard laptops, while compact sequence-to-sequence models like Xenova/flan-t5-small generate concise answers from retrieved context.

To keep the user interface responsive during model downloads and inference, heavy neural network computations should run inside a dedicated Web Worker. Once downloaded from Hugging Face Hub, model weights are cached automatically in the browser's Cache API so subsequent visits start almost instantaneously.`
  },
  {
    id: 'doc-cicd-pages',
    title: 'Automated CI-CD with GitHub Actions.md',
    content: `Continuous Integration and Continuous Deployment (CI/CD) automates testing, bundling, and publishing web applications every time code is pushed to the main branch.

In this project, a GitHub Actions workflow triggers on pushes to main. First, the build job checks out the repository, installs dependencies deterministically with npm ci, executes the automated unit test suite via npm test, and runs Vite to produce an optimized static bundle inside the dist directory.

Next, the workflow uploads the dist folder as a GitHub Pages artifact using actions/upload-pages-artifact and publishes it globally with actions/deploy-pages. Because the entire RAG engine runs client-side with relative asset paths, GitHub Pages hosts the production application for free over HTTPS with zero server maintenance.`
  }
];

export const SUGGESTED_QUESTIONS = [
  'What are the two main phases of a RAG pipeline?',
  'How does Transformers.js run AI models inside the browser?',
  'Why should neural network inference run inside a Web Worker?',
  'How does the GitHub Actions workflow deploy this app?'
];
