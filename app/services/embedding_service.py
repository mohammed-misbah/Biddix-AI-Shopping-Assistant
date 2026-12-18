from collections import OrderedDict
from hashlib import sha256
from threading import Lock

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings


class EmbeddingService:

    def __init__(self):
        self.model = SentenceTransformer(
            settings.MODEL_NAME
        )

        self._vectors: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._encode_lock = Lock()

    def embed_text(self, text: str) -> np.ndarray:
        # Cache vectors only. Always apply this turn's filters and look up
        # products again. Avoid retaining raw customer text as a cache key.
        key = sha256(text.encode("utf-8")).digest()
        with self._encode_lock:
            vector = self._vectors.get(key)
            if vector is None:
                vector = np.asarray(
                    self.model.encode(text, normalize_embeddings=True),
                    dtype="float32",
                )
                self._vectors[key] = vector
                if len(self._vectors) > 256:
                    self._vectors.popitem(last=False)
            else:
                self._vectors.move_to_end(key)
            return vector.copy()

    def embed_texts(
        self,
        texts: list[str],
    ) -> np.ndarray:

        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        print(f"Embedding {len(texts)} texts into vectors of dimension {vectors.shape[1]}.")

        return np.asarray(
            vectors,
            dtype="float32",
        )


embedding_service = EmbeddingService()