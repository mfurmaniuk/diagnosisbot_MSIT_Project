"""Intent routing by sentence-embedding similarity.

Each example pattern in intents.json is embedded once at startup. A message is
embedded the same way and routed to the intent that owns the most similar
pattern. Known disease names are masked first; otherwise the name dominates the
embedding and "Treatment for Typhoid" lands next to "Explain Typhoid".
There is nothing to train: adding a pattern to intents.json is enough.
"""

import os
import re

# Transformers probes for TensorFlow on import and fails on Keras 3. Only the
# PyTorch side is needed here, so switch that probe off before importing it.
os.environ.setdefault("USE_TF", "0")

import numpy as np

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


DISEASE_MASK = "this disease"


def load_encoder():
    """Load the local embedding model (downloaded once, then cached)."""
    from sentence_transformers import SentenceTransformer
    try:
        # Prefer the cached copy so that startup works offline.
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
    except Exception:
        print(f"Downloading embedding model {EMBEDDING_MODEL} (first run only)...")
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


class IntentRouter:
    """Nearest-example intent classifier over normalized sentence embeddings."""

    def __init__(self, intents, encoder, disease_names=()):
        # Longest first, so "Hepatitis B" is masked whole.
        names = sorted(filter(None, disease_names), key=len, reverse=True)
        self._names = re.compile(
            r"(?<!\w)(" + "|".join(map(re.escape, names)) + r")(?!\w)",
            re.IGNORECASE) if names else None
        pairs = [(pattern, intent["tag"])
                 for intent in intents["intents"] for pattern in intent["patterns"]]
        # Keep the unmasked originals too: they help with diseases not in the data.
        pairs += [(masked, tag) for pattern, tag in pairs
                  if (masked := self.mask(pattern)) != pattern]
        pairs = list(dict.fromkeys(pairs))
        self.patterns = [pattern for pattern, _ in pairs]
        self.tags = [tag for _, tag in pairs]
        self.encoder = encoder
        self.embeddings = self._encode(self.patterns)

    def mask(self, text):
        """Replace known disease names with a neutral placeholder."""
        return self._names.sub(DISEASE_MASK, text) if self._names else text

    def _encode(self, texts):
        return np.asarray(self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False))

    def predict(self, text):
        """Return (tag, cosine similarity) of the closest example pattern."""
        scores = self.embeddings @ self._encode([self.mask(text)])[0]
        best = int(np.argmax(scores))
        return self.tags[best], float(scores[best])
