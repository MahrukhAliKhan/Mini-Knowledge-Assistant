# File: src/session_store.py
import os
import json
import uuid

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


class SessionStore:
    """
    Simple JSON-backed session store for conversation history.
    Structure: { session_id: [ {"role": "user"/"assistant", "text": ...}, ... ] }
    """

    def __init__(self, path: str = os.path.join(DATA_DIR, "sessions.json")):
        self.path = path
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                self.sessions = json.load(f)
        else:
            self.sessions = {}

    def new_session(self):
        sid = str(uuid.uuid4())
        self.sessions[sid] = []
        self._save()
        return sid

    def append(self, session_id: str, role: str, text: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": role, "text": text})
        self._save()

    def get(self, session_id: str):
        return self.sessions.get(session_id, [])

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.sessions, f, ensure_ascii=False, indent=2)