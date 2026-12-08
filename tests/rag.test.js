import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { chunkDocument, splitIntoSentences } from '../src/rag/chunker.js';
import { VectorStore, cosineSimilarity, computeLexicalScore } from '../src/rag/vectorStore.js';
import { buildRagPrompt, synthesizeExtractiveAnswer } from '../src/rag/promptBuilder.js';

describe('chunker', () => {
  it('splits paragraphs into sentences cleanly', () => {
    const sentences = splitIntoSentences('RAG reduces hallucinations. It retrieves documents! Does it work?');
    assert.equal(sentences.length, 3);
    assert.equal(sentences[0], 'RAG reduces hallucinations.');
    assert.equal(sentences[2], 'Does it work?');
  });

  it('creates overlapping chunks with metadata', () => {
    const doc = {
      id: 'doc-1',
      title: 'Guide.md',
      content:
        'Sentence one introduces Retrieval-Augmented Generation for web developers. ' +
        'Sentence two explains how embeddings capture semantic meaning in vector space. ' +
        'Sentence three describes cosine similarity ranking across indexed passages. ' +
        'Sentence four explains prompt grounding to prevent model hallucinations.'
    };

    const chunks = chunkDocument(doc, { chunkSize: 160, overlap: 65 });
    assert.ok(chunks.length >= 2, 'Expected multiple chunks');
    assert.equal(chunks[0].docId, 'doc-1');
    assert.equal(chunks[0].docTitle, 'Guide.md');
    assert.equal(chunks[0].index, 0);
    assert.ok(chunks[0].charCount <= 160);
  });
});

describe('vectorStore', () => {
  it('computes exact cosine similarity', () => {
    assert.equal(cosineSimilarity([1, 0, 0], [1, 0, 0]), 1);
    assert.equal(cosineSimilarity([1, 0, 0], [0, 1, 0]), 0);
    assert.equal(cosineSimilarity([0, 0, 0], [1, 2, 3]), 0);
  });

  it('computes lexical relevance scores in [0, 1]', () => {
    const high = computeLexicalScore('cosine similarity search', 'Cosine similarity powers vector search.');
    const low = computeLexicalScore('cosine similarity search', 'Baking sourdough bread takes patience.');
    assert.ok(high > low);
    assert.ok(high <= 1 && low >= 0);
  });

  it('ranks hybrid semantic + lexical results accurately', () => {
    const store = new VectorStore();
    store.addEntries([
      {
        id: 'c1',
        docId: 'd1',
        docTitle: 'AI.md',
        index: 0,
        text: 'Transformers.js runs ONNX models in the browser using WebAssembly.',
        charCount: 65,
        embedding: [0.95, 0.2, 0.1]
      },
      {
        id: 'c2',
        docId: 'd2',
        docTitle: 'Cooking.md',
        index: 0,
        text: 'Boil pasta for eight minutes in salted water.',
        charCount: 45,
        embedding: [0.05, 0.98, 0.1]
      }
    ]);

    const results = store.search('How does Transformers.js run in the browser?', [0.96, 0.18, 0.12], {
      topK: 2
    });

    assert.equal(results.length, 2);
    assert.equal(results[0].id, 'c1');
    assert.ok(results[0].score > 0.7);
    assert.ok(results[0].score > results[1].score * 2);

    const filtered = store.search('How does Transformers.js run in the browser?', [0.96, 0.18, 0.12], {
      topK: 2,
      minScore: 0.5
    });
    assert.equal(filtered.length, 1);
    assert.equal(filtered[0].id, 'c1');
  });
});

describe('promptBuilder', () => {
  it('constructs a grounded prompt containing context and question', () => {
    const prompt = buildRagPrompt('What is RAG?', [
      {
        docTitle: 'RAG.md',
        text: 'RAG combines retrieval with generation.',
        score: 0.91
      }
    ]);

    assert.match(prompt, /\[1\] \(RAG\.md\): RAG combines retrieval with generation\./);
    assert.match(prompt, /Question: What is RAG\?/);
    assert.match(prompt, /Answer:/);
  });

  it('synthesizes grounded extractive answers with citations', () => {
    const result = synthesizeExtractiveAnswer('How does GitHub Actions deploy?', [
      {
        id: 'c1',
        docTitle: 'CI.md',
        text: 'GitHub Actions runs automated tests and builds the dist folder. It deploys directly to GitHub Pages.',
        score: 0.88
      }
    ]);

    assert.ok(result.answer.includes('[1]'));
    assert.deepEqual(result.citations, [1]);
  });
});
