import { splitIntoSentences } from './chunker.js';
import { computeLexicalScore } from './vectorStore.js';

/**
 * Builds a concise, grounded prompt optimized for compact seq2seq models
 * such as Flan-T5-Small (512-token encoder limit).
 *
 * @param {string} question
 * @param {Array<{ docTitle: string, text: string, score: number }>} chunks
 * @param {number} [maxContextChars=1300]
 * @returns {string}
 */
export function buildRagPrompt(question, chunks, maxContextChars = 1300) {
  const contextParts = [];
  let usedChars = 0;

  for (let i = 0; i < chunks.length; i += 1) {
    const chunk = chunks[i];
    const header = `[${i + 1}] (${chunk.docTitle}): `;
    const remaining = maxContextChars - usedChars - header.length;
    if (remaining < 80) break;

    const snippet =
      chunk.text.length > remaining
        ? `${chunk.text.slice(0, remaining - 3).trim()}...`
        : chunk.text;

    const block = `${header}${snippet}`;
    contextParts.push(block);
    usedChars += block.length + 1;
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

/**
 * Deterministic extractive answer synthesizer used in Fast Mode or as fallback
 * when the local generative LLM is disabled or unavailable.
 *
 * @param {string} question
 * @param {Array<{ id: string, docTitle: string, text: string, score: number }>} chunks
 */
export function synthesizeExtractiveAnswer(question, chunks) {
  if (!chunks || chunks.length === 0) {
    return {
      answer:
        'No relevant passages were found in the indexed knowledge base. Try loading a sample document or rephrasing your question.',
      citations: []
    };
  }

  const candidateSentences = [];
  chunks.forEach((chunk, chunkIdx) => {
    const sentences = splitIntoSentences(chunk.text);
    sentences.forEach((sentence) => {
      const lexical = computeLexicalScore(question, sentence);
      const combined = 0.6 * chunk.score + 0.4 * lexical;
      candidateSentences.push({
        sentence,
        combined,
        sourceIndex: chunkIdx + 1,
        docTitle: chunk.docTitle
      });
    });
  });

  candidateSentences.sort((a, b) => b.combined - a.combined);

  const selected = [];
  const seen = new Set();
  for (const item of candidateSentences) {
    const key = item.sentence.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    selected.push(item);
    if (selected.length >= 3) break;
  }

  const formatted = selected
    .map((item) => `${item.sentence} [${item.sourceIndex}]`)
    .join(' ');

  const citations = [...new Set(selected.map((s) => s.sourceIndex))].sort((a, b) => a - b);

  return {
    answer: formatted,
    citations
  };
}
