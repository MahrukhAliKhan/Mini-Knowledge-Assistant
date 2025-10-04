import os
import logging
from typing import Dict, Any, List

from langgraph.graph import StateGraph, END

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

from groq import Groq

# Configure logging for this module
logger = logging.getLogger(__name__)


# ---------------------------
# Embeddings + Vector Store
# ---------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# FAISS index - Global variables to persist across requests
embedding_dim = 384  # dimension of MiniLM embeddings
index = faiss.IndexFlatL2(embedding_dim)
doc_store: List[Dict[str, Any]] = []

# Flag to track if index has been initialized
_index_initialized = False


def add_to_index(text: str, meta: Dict[str, Any]):
    """Add text chunks to FAISS index with metadata"""
    logger.debug(f"Adding text chunk to index: {text[:100]}...")
    vec = embedder.encode([text], show_progress_bar=False)
    index.add(np.array(vec, dtype=np.float32))
    doc_store.append({"text": text, "meta": meta})
    logger.debug(f"Index now contains {index.ntotal} vectors")


def search_index(query: str, k: int = 5):
    """Retrieve top-k chunks from FAISS index"""
    if index.ntotal == 0:
        logger.warning("FAISS index is empty, no documents to search")
        return []
    logger.debug(f"Searching index for query: {query[:100]}...")
    vec = embedder.encode([query], show_progress_bar=False)
    D, I = index.search(np.array(vec, dtype=np.float32), k)
    results = [doc_store[i] for i in I[0] if i < len(doc_store)]
    logger.debug(f"Found {len(results)} results from search")
    return results

def get_index_status():
    """Get the current status of the FAISS index"""
    return {
        "total_vectors": index.ntotal,
        "total_documents": len(doc_store),
        "embedding_dim": embedding_dim
    }


# ---------------------------
# State
# ---------------------------
class ChatState(dict):
    """Graph state dictionary"""


# ---------------------------
# Nodes
# ---------------------------
def retrieval_node(state: ChatState):
    q = state.get("question", "")
    logger.info(f"Retrieval node processing question: {q[:100]}...")
    results = search_index(q, k=5)
    state["retrieved"] = results
    logger.info(f"Retrieved {len(results)} documents")
    return state


def conditional_node(state: ChatState):
    """Decide if we have retrieved documents or not"""
    results = state.get("retrieved", [])
    if not results:
        logger.warning("No documents retrieved, using fallback response")
        # Put fallback message in state
        state["answer"] = "No answer found. Please upload documents or refine your query."
        state["sources"] = []
        return state
    else:
        logger.info(f"Proceeding to LLM with {len(results)} retrieved documents")
        return state


def llm_node(state: ChatState):
    q = state.get("question", "")
    retrieved = state.get("retrieved", [])[:5]
    
    logger.info(f"LLM node processing question with {len(retrieved)} context documents")

    snippets = []
    for r in retrieved:
        src = r.get("meta", {}).get("source", f"chunk-{r.get('id')}")
        snippets.append(f"---\nSource: {src}\n{r.get('text','')[:800]}\n")

    messages = [
        {"role": "system", "content": "You are a helpful knowledge assistant. Use the provided snippets."},
        {"role": "user", "content": f"QUESTION: {q}\n\nCONTEXT:\n{''.join(snippets)}"},
    ]

    # Groq settings
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    if not api_key:
        logger.error("GROQ_API_KEY not configured")
        state["answer"] = "Groq not configured. Please set GROQ_API_KEY."
        return state

    try:
        logger.info(f"Calling Groq API with model: {model}")
        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=512,
            temperature=0.0,
        )
        ans = resp.choices[0].message.content.strip()
        logger.info("Groq API call successful")
    except Exception as e:
        logger.error(f"Groq API error: {str(e)}")
        ans = f"Groq error: {str(e)}"

    state["answer"] = ans
    state["sources"] = [{"source": r.get("meta", {}).get("source", "")} for r in retrieved]
    logger.info(f"Generated answer: {ans[:100]}...")
    return state


# ---------------------------
# Build Graph
# ---------------------------
def build_graph():
    sg = StateGraph(ChatState)

    sg.add_node("retrieval", retrieval_node)
    sg.add_node("conditional", conditional_node)
    sg.add_node("llm", llm_node)

    sg.set_entry_point("retrieval")

    # Edges
    sg.add_edge("retrieval", "conditional")
    sg.add_conditional_edges(
        "conditional",
        lambda state: "llm" if state.get("retrieved") else "end",
        {
            "llm": "llm",
            "end": END,
        },
    )
    sg.add_edge("llm", END)

    return sg.compile()
