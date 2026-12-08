/**
 * Lightweight in-browser Vector Store combining dense Cosine Similarity
 * with lexical keyword scoring (Hybrid Retrieval).
 */

const STOP_WORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can', 'do', 'does', 'for',
  'from', 'how', 'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the',
  'this', 'to', 'was', 'what', 'when', 'where', 'which', 'who', 'why', 'with',
  'you', 'your', 'el', 'la', 'los', 'las', 'un', 'una', 'de', 'del', 'en',
  'y', 'o', 'que', 'por', 'para', 'con', 'como', 'es', 'son', 'se', 'su'
]);

/**
 * Normalizes and tokenizes text for lexical matching.
 * @param {string} text
 * @returns {string[]}
 */
export function tokenize(text) {
  return String(text ?? '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .filter((token) => token.length > 1 && !STOP_WORDS.has(token));
}

/**
 * Computes cosine similarity between two equal-length numeric vectors.
 * @param {ArrayLike<number>} vecA
 * @param {ArrayLike<number>} vecB
 * @returns {number}
 */
export function cosineSimilarity(vecA, vecB) {
  if (!vecA || !vecB || vecA.length === 0 || vecA.length !== vecB.length) {
    return 0;
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < vecA.length; i += 1) {
    const a = vecA[i];
    const b = vecB[i];
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }

  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

/**
 * Computes a normalized lexical overlap + term frequency score in [0, 1].
 * @param {string} query
 * @param {string} text
 * @returns {number}
 */
export function computeLexicalScore(query, text) {
  const queryTokens = [...new Set(tokenize(query))];
  if (queryTokens.length === 0) return 0;

  const docTokens = tokenize(text);
  if (docTokens.length === 0) return 0;

  const freqMap = new Map();
  for (const token of docTokens) {
    freqMap.set(token, (freqMap.get(token) || 0) + 1);
  }

  let matched = 0;
  let tfBoost = 0;

  for (const qt of queryTokens) {
    const count = freqMap.get(qt) || 0;
    if (count > 0) {
      matched += 1;
      // Diminishing returns for repeated terms (BM25-like saturation)
      tfBoost += count / (count + 1.5);
    }
  }

  const coverage = matched / queryTokens.length;
  const density = tfBoost / queryTokens.length;
  return Math.min(1, 0.7 * coverage + 0.3 * density);
}

export class VectorStore {
  constructor() {
    /** @type {Array<{ id: string, docId: string, docTitle: string, index: number, text: string, charCount: number, embedding: number[] | null }>} */
    this.entries = [];
  }

  get size() {
    return this.entries.length;
  }

  addEntries(items) {
    for (const item of items) {
      this.entries.push(item);
    }
  }

  removeDocument(docId) {
    this.entries = this.entries.filter((entry) => entry.docId !== docId);
  }

  clear() {
    this.entries = [];
  }

  /**
   * Hybrid semantic + lexical retrieval over indexed chunks.
   * @param {string} queryText
   * @param {ArrayLike<number> | null} queryEmbedding
   * @param {{ topK?: number, alpha?: number, minScore?: number }} [options]
   */
  search(queryText, queryEmbedding, options = {}) {
    const topK = options.topK ?? 4;
    const alpha = options.alpha ?? 0.78;
    const minScore = options.minScore ?? 0.08;

    const scored = this.entries.map((entry) => {
      const lexicalScore = computeLexicalScore(queryText, entry.text);
      const hasVectors = Boolean(queryEmbedding && entry.embedding);
      const rawSemantic = hasVectors ? cosineSimilarity(queryEmbedding, entry.embedding) : 0;
      const semanticScore = Math.max(0, rawSemantic);

      const score = hasVectors
        ? alpha * semanticScore + (1 - alpha) * lexicalScore
        : lexicalScore;

      return {
        ...entry,
        score,
        semanticScore,
        lexicalScore
      };
    });

    return scored
      .filter((item) => item.score >= minScore)
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
  }
}
