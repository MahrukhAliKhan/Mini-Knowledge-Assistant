# File: src/vector_store.py
import os
import json
import threading
from typing import List, Dict, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


class FaissStore:
    """
    Simple FAISS-backed store using sentence-transformers embeddings.
    Stores:
      - faiss index at data/faiss.index
      - metadata list at data/meta.json (list of {id, text, metadata})
    """

    def __init__(
        self,
        index_path: str = os.path.join(DATA_DIR, "faiss.index"),
        meta_path: str = os.path.join(DATA_DIR, "meta.json"),
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.index_path = index_path
        self.meta_path = meta_path
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.lock = threading.RLock()
        # load or init index
        if os.path.exists(self.index_path):
            try:
                self.index = faiss.read_index(self.index_path)
            except Exception:
                # fallback to new index
                self.index = faiss.IndexFlatIP(self.dim)
        else:
            self.index = faiss.IndexFlatIP(self.dim)  # inner product on normalized vectors -> cosine
        # load metadata
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
        else:
            self.meta = []
        self.next_id = len(self.meta)

    def _save(self):
        with self.lock:
            faiss.write_index(self.index, self.index_path)
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(self.meta, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _normalize(v: np.ndarray):
        norms = np.linalg.norm(v, axis=1, keepdims=True) + 1e-10
        return v / norms

    def add_texts(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> List[int]:
        """
        Add texts (chunks) to the FAISS index. Returns list of numeric ids.
        """
        if metadatas is None:
            metadatas = [{} for _ in texts]
        with self.lock:
            embs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            embs = self._normalize(embs).astype(np.float32)
            self.index.add(embs)
            ids = []
            for t, m in zip(texts, metadatas):
                entry = {"id": self.next_id, "text": t, "meta": m}
                self.meta.append(entry)
                ids.append(self.next_id)
                self.next_id += 1
            self._save()
        return ids

    def search(self, query: str, k: int = 5) -> List[dict]:
        """
        Returns list of dicts: {'id', 'text', 'meta', 'score'}
        """
        with self.lock:
            if self.index.ntotal == 0:
                return []
            q_emb = self.model.encode([query], convert_to_numpy=True)
            q_emb = self._normalize(q_emb).astype(np.float32)
            D, I = self.index.search(q_emb, k)
            results = []
            for idx, score in zip(I[0], D[0]):
                if idx < 0 or idx >= len(self.meta):
                    continue
                m = self.meta[idx]
                results.append({"id": m["id"], "text": m["text"], "meta": m.get("meta", {}), "score": float(score)})
            return results

    def get_all_texts(self) -> List[str]:
        return [m["text"] for m in self.meta]

    def get_meta_by_id(self, idx: int) -> dict:
        if 0 <= idx < len(self.meta):
            return self.meta[idx]
        return {}