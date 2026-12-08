import { pipeline, env } from '@huggingface/transformers';

// Always fetch ONNX weights from Hugging Face Hub and cache them in the browser Cache API.
env.allowLocalModels = false;
env.useBrowserCache = true;

const EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2';
const GENERATOR_MODEL = 'Xenova/flan-t5-small';

let embedderPromise = null;
let generatorPromise = null;

function createProgressCallback(stage) {
  return (event) => {
    self.postMessage({
      type: 'progress',
      stage,
      status: event.status,
      file: event.file || '',
      progress: typeof event.progress === 'number' ? Math.round(event.progress) : null
    });
  };
}

async function getEmbedder() {
  if (!embedderPromise) {
    embedderPromise = pipeline('feature-extraction', EMBEDDING_MODEL, {
      dtype: 'q8',
      progress_callback: createProgressCallback('embedder')
    }).catch((err) => {
      embedderPromise = null;
      throw err;
    });
  }
  return embedderPromise;
}

async function getGenerator() {
  if (!generatorPromise) {
    generatorPromise = pipeline('text2text-generation', GENERATOR_MODEL, {
      dtype: 'q8',
      progress_callback: createProgressCallback('generator')
    }).catch((err) => {
      generatorPromise = null;
      throw err;
    });
  }
  return generatorPromise;
}

async function embedText(extractor, text) {
  const output = await extractor(text, {
    pooling: 'mean',
    normalize: true
  });
  return Array.from(output.data);
}

self.addEventListener('message', async (event) => {
  const { id, type, payload } = event.data || {};

  try {
    if (type === 'init-embedder') {
      await getEmbedder();
      self.postMessage({ id, ok: true, result: { model: EMBEDDING_MODEL } });
      return;
    }

    if (type === 'embed-batch') {
      const extractor = await getEmbedder();
      const texts = payload.texts || [];
      const embeddings = [];

      for (let i = 0; i < texts.length; i += 1) {
        const vector = await embedText(extractor, texts[i]);
        embeddings.push(vector);
        self.postMessage({
          type: 'index-progress',
          current: i + 1,
          total: texts.length
        });
      }

      self.postMessage({ id, ok: true, result: { embeddings } });
      return;
    }

    if (type === 'embed-query') {
      const extractor = await getEmbedder();
      const embedding = await embedText(extractor, payload.text);
      self.postMessage({ id, ok: true, result: { embedding } });
      return;
    }

    if (type === 'init-generator') {
      await getGenerator();
      self.postMessage({ id, ok: true, result: { model: GENERATOR_MODEL } });
      return;
    }

    if (type === 'generate') {
      const startedAt = performance.now();
      const generator = await getGenerator();
      const output = await generator(payload.prompt, {
        max_new_tokens: payload.maxNewTokens ?? 160,
        do_sample: false,
        repetition_penalty: 1.15
      });
      const elapsedMs = Math.round(performance.now() - startedAt);
      const generatedText = output?.[0]?.generated_text?.trim() || '';

      self.postMessage({
        id,
        ok: true,
        result: {
          text: generatedText,
          elapsedMs,
          model: GENERATOR_MODEL
        }
      });
      return;
    }

    throw new Error(`Unsupported worker command: ${type}`);
  } catch (error) {
    self.postMessage({
      id,
      ok: false,
      error: error?.message || String(error)
    });
  }
});
