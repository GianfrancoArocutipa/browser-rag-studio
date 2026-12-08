/**
 * Sentence-aware overlapping text chunker for client-side RAG.
 */

const DEFAULT_OPTIONS = {
  chunkSize: 420,
  overlap: 80
};

/**
 * Splits raw text into clean paragraphs and sentences while keeping punctuation intact.
 * @param {string} text
 * @returns {string[]}
 */
export function splitIntoSentences(text) {
  const normalized = String(text ?? '')
    .replace(/\r\n/g, '\n')
    .replace(/[ \t]+/g, ' ')
    .trim();

  if (!normalized) return [];

  const paragraphs = normalized
    .split(/\n{2,}/)
    .map((p) => p.replace(/\n+/g, ' ').trim())
    .filter(Boolean);

  const sentences = [];
  for (const paragraph of paragraphs) {
    const matches = paragraph.match(/[^.!?]+(?:[.!?]+|$)/g) || [paragraph];
    for (const raw of matches) {
      const sentence = raw.trim();
      if (sentence) sentences.push(sentence);
    }
  }
  return sentences;
}

/**
 * Slices a single long segment into word-bounded pieces <= maxLen.
 * @param {string} segment
 * @param {number} maxLen
 * @returns {string[]}
 */
function splitLongSegment(segment, maxLen) {
  if (segment.length <= maxLen) return [segment];
  const words = segment.split(/\s+/);
  const parts = [];
  let current = '';

  for (const word of words) {
    if (!current) {
      current = word;
    } else if (current.length + 1 + word.length <= maxLen) {
      current += ` ${word}`;
    } else {
      parts.push(current);
      current = word;
    }
  }
  if (current) parts.push(current);
  return parts;
}

/**
 * Splits a document into overlapping text chunks with metadata.
 * @param {{ id: string, title: string, content: string }} doc
 * @param {{ chunkSize?: number, overlap?: number }} [options]
 */
export function chunkDocument(doc, options = {}) {
  const chunkSize = Math.max(120, Number(options.chunkSize ?? DEFAULT_OPTIONS.chunkSize));
  const overlap = Math.min(
    Math.floor(chunkSize * 0.45),
    Math.max(0, Number(options.overlap ?? DEFAULT_OPTIONS.overlap))
  );

  const rawSentences = splitIntoSentences(doc.content);
  if (rawSentences.length === 0) return [];

  const units = rawSentences.flatMap((s) => splitLongSegment(s, chunkSize));
  const chunks = [];
  let buffer = [];
  let bufferLen = 0;

  const flushChunk = () => {
    const text = buffer.join(' ').trim();
    if (!text) return;
    const index = chunks.length;
    chunks.push({
      id: `${doc.id}::chunk-${index}`,
      docId: doc.id,
      docTitle: doc.title,
      index,
      text,
      charCount: text.length
    });
  };

  for (const unit of units) {
    const projectedLen = bufferLen === 0 ? unit.length : bufferLen + 1 + unit.length;
    if (projectedLen > chunkSize && buffer.length > 0) {
      flushChunk();

      // Retain trailing sentences that fit within the overlap budget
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
