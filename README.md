# 📚 Mini Knowledge Assistant with LangGraph + RAG

> **Project**  
> A complete RAG (Retrieval-Augmented Generation) system with LangGraph workflow orchestration

---

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)
```bash
python setup_and_run.py
```

### Option 2: Manual Setup
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up environment (add your Groq API key)
cp env_template.txt .env
# Edit .env and add your GROQ_API_KEY

# 3. Run the server
python run.py
```

### Option 3: Test the System
```bash
python test_system.py
```

---

## 🌐 Access Points

- **API**: http://localhost:8000
- **Web UI**: http://localhost:8000/ui
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/

---

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Web UI        │    │   FastAPI        │    │   LangGraph     │
│   (HTML/JS)     │◄──►│   REST API       │◄──►│   Workflow      │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌──────────────────┐    ┌─────────────────┐
                       │   Document       │    │   Groq LLM      │
                       │   Upload &       │    │   (Llama 3.x)   │
                       │   Processing     │    └─────────────────┘
                       └──────────────────┘
                                │
                                ▼
                       ┌──────────────────┐
                       │   FAISS Vector   │
                       │   Database       │
                       └──────────────────┘
```

---

## ⚙️ Tech Stack

- **FastAPI** → Web backend (REST APIs)  
- **FAISS** → Vector database for embeddings  
- **SentenceTransformers** → Document embeddings (`all-MiniLM-L6-v2`)  
- **LangGraph** → Workflow orchestration (retrieval → conditional → LLM)  
- **Groq LLMs** → Hosted Llama 3.x models (`llama-3.1-8b-instant`)  
- **pypdf** → PDF parsing & text extraction  

---

## 🔧 Features

### ✅ Implemented
- **Document Upload**: PDF and text file support
- **Vector Search**: FAISS-based similarity search
- **LangGraph Workflow**: Conditional branching and state management
- **RAG Pipeline**: Retrieval → Generation with context
- **Web UI**: Easy-to-use interface for testing
- **Session Management**: Conversation history tracking
- **Error Handling**: Comprehensive error management

### 🎯 Key Components
1. **Document Processing**: Smart chunking with overlap
2. **Vector Indexing**: FAISS with sentence transformers
3. **LangGraph Flow**: 
   - Retrieval node (vector search)
   - Conditional node (fallback logic)
   - LLM node (answer generation)
4. **API Endpoints**:
   - `POST /upload` - Upload documents
   - `POST /chat` - Ask questions
   - `GET /ui` - Web interface

---

## 📝 Usage Examples

### Upload a Document
```bash
curl -X POST "http://localhost:8000/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_docs/sample_document.txt"
```

### Ask a Question
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "test_session",
    "question": "What are the key features of this system?"
  }'
```

### Using the Web UI
1. Go to http://localhost:8000/ui
2. Upload a document using the file input
3. Ask questions in the chat interface
4. View conversation history

---

## 🔑 Environment Configuration

Create a `.env` file with:
```env
# Required for chat functionality
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant

# Optional
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=info
```

---

## 🐛 Troubleshooting

### Common Issues

1. **"No chunks created"**: Check if PDF has extractable text
2. **"GROQ_API_KEY not configured"**: Set your Groq API key in .env
3. **"Server not running"**: Run `python run.py` first
4. **"No documents retrieved"**: Upload documents before asking questions

### Debug Mode
```bash
# Run with debug logging
LOG_LEVEL=debug python run.py
```

---

## 📊 System Status

- ✅ Document upload and indexing
- ✅ Vector similarity search
- ✅ LangGraph workflow execution
- ✅ RAG answer generation
- ✅ Web UI interface
- ✅ Error handling and logging
- ✅ Session management

---

## 🎯 Assessment Requirements Met

This implementation fulfills the Dynafy assessment requirements:
- **RAG System**: Complete retrieval-augmented generation pipeline
- **LangGraph Integration**: Workflow orchestration with conditional logic
- **Document Processing**: PDF and text file support
- **Vector Search**: FAISS-based similarity search
- **LLM Integration**: Groq API for answer generation
- **REST API**: FastAPI-based web service
- **User Interface**: Web UI for easy interaction
