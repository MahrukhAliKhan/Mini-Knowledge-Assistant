# File: src/keyword_store.py
import os
import json
from typing import List, Dict, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


class KeywordStore:
    """
    Simple TF-IDF keyword retriever. Rebuilds vectorizer on every add (simple, fine for small datasets).
    """

    def __init__(self, chunks_path: str = os.path.join(DATA_DIR, "chunks.json")):
        self.chunks_path = chunks_path
        if os.path.exists(self.chunks_path):
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
        else:
            self.chunks = []  # each chunk: {"id": int, "text": ..., "meta": {}}
        self._rebuild()

    def _rebuild(self):
        texts = [c["text"] for c in self.chunks]
        if texts:
            self.vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        else:
            self.vectorizer = None
            self.tfidf_matrix = None

    def add_texts(self, texts: List[str], metadatas: Optional[List[dict]] = None, starting_id: Optional[int] = None):
        if metadatas is None:
            metadatas = [{} for _ in texts]
        if starting_id is None:
            starting_id = max([c["id"] for c in self.chunks], default=-1) + 1
        for i, (t, m) in enumerate(zip(texts, metadatas)):
            entry = {"id": starting_id + i, "text": t, "meta": m}
            self.chunks.append(entry)
        # persist and rebuild
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)
        self._rebuild()

    def search(self, query: str, k: int = 5) -> List[dict]:
        if self.vectorizer is None or self.tfidf_matrix is None or not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = linear_kernel(q_vec, self.tfidf_matrix).flatten()
        top_idx = sims.argsort()[::-1][:k]
        results = []
        for idx in top_idx:
            if sims[idx] <= 0:
                continue
            c = self.chunks[idx]
            results.append({"id": c["id"], "text": c["text"], "meta": c.get("meta", {}), "score": float(sims[idx])})
        return results