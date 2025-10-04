import os
import logging
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List

from src.langgraph_flow import add_to_index, build_graph
from pypdf import PdfReader

# Configure logging
import sys

# Create a custom handler that handles Unicode properly on Windows
class UnicodeStreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            msg = self.format(record)
            # Replace emojis with text equivalents for Windows compatibility
            msg = msg.replace('🚀', '[START]')
            msg = msg.replace('🛑', '[STOP]')
            msg = msg.replace('✅', '[OK]')
            msg = msg.replace('⚠️', '[WARN]')
            msg = msg.replace('❌', '[ERROR]')
            msg = msg.replace('🔍', '[DEBUG]')
            stream = self.stream
            stream.write(msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        UnicodeStreamHandler(sys.stdout),  # Console output with Unicode handling
        logging.FileHandler('app.log', encoding='utf-8')  # File output with UTF-8
    ]
)
logger = logging.getLogger(__name__)

# ---------------------------
# App Initialization
# ---------------------------
app = FastAPI(title="Mini Knowledge Assistant - Dynafy")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Build LangGraph
logger.info("Building LangGraph workflow...")
graph = build_graph()
logger.info("LangGraph workflow built successfully")


# ---------------------------
# Models
# ---------------------------
class ChatRequest(BaseModel):
    session_id: str
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[dict] = []


# ---------------------------
# Routes
# ---------------------------
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF or text file and index it into FAISS.
    """
    logger.info(f"Starting upload of file: {file.filename}")
    content = ""

    try:
        if file.filename.endswith(".pdf"):
            logger.info("Processing PDF file...")
            pdf = PdfReader(file.file)
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    content += text + "\n"
            logger.info(f"Extracted text from {len(pdf.pages)} pages")
        else:
            logger.info("Processing text file...")
            content = (await file.read()).decode("utf-8")

        # Better chunking with proper text cleaning
        content = content.strip()
        if not content:
            logger.warning("No content extracted from file")
            return {"status": "error", "message": "No content extracted from file", "filename": file.filename}
        
        # Simple chunking with overlap
        chunk_size = 500
        overlap = 100
        chunks = []
        for i in range(0, len(content), chunk_size - overlap):
            chunk = content[i:i+chunk_size].strip()
            if chunk and len(chunk) > 50:  # Only keep meaningful chunks
                chunks.append(chunk)
        
        logger.info(f"Created {len(chunks)} chunks from content")
        
        if not chunks:
            logger.warning("No valid chunks created from content")
            return {"status": "error", "message": "No valid chunks created from content", "filename": file.filename}

        for i, chunk in enumerate(chunks):
            add_to_index(chunk, {"source": file.filename, "chunk_id": i})

        logger.info(f"Successfully indexed {len(chunks)} chunks for file: {file.filename}")
        return {"status": "success", "chunks_indexed": len(chunks), "filename": file.filename}
    
    except Exception as e:
        logger.error(f"Error uploading file {file.filename}: {str(e)}")
        return {"status": "error", "message": str(e), "filename": file.filename}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Ask a question using RAG pipeline.
    """
    logger.info(f"Chat request received - Session: {req.session_id}, Question: {req.question[:100]}...")
    
    try:
        # Check if we have any documents indexed
        from src.langgraph_flow import get_index_status
        status = get_index_status()
        if status["total_vectors"] == 0:
            logger.warning("No documents indexed, returning fallback response")
            return ChatResponse(
                answer="No documents have been uploaded yet. Please upload a document first.", 
                sources=[]
            )
        
        state = {"question": req.question, "session_id": req.session_id}
        logger.info("Invoking LangGraph workflow...")
        result = graph.invoke(state)
        logger.info("LangGraph workflow completed")

        # Always return safe defaults
        if not isinstance(result, dict):
            logger.warning("Unexpected pipeline output format")
            return ChatResponse(answer="No answer (unexpected pipeline output)", sources=[])

        answer = result.get("answer", "No answer")
        sources = result.get("sources", [])
        logger.info(f"Generated answer with {len(sources)} sources")
        
        return ChatResponse(answer=answer, sources=sources)
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}", exc_info=True)
        return ChatResponse(answer=f"Error: {str(e)}", sources=[])


@app.get("/")
def root():
    logger.info("Root endpoint accessed")
    return {"message": "[START] Mini Knowledge Assistant API is running"}

@app.get("/ui")
def ui():
    """Serve the web UI"""
    return FileResponse("static/index.html")

@app.get("/status")
def status():
    """Get system status including index information"""
    from src.langgraph_flow import get_index_status
    status = get_index_status()
    return {
        "status": "running",
        "index": status,
        "message": "System is operational"
    }


# ---------------------------
# Startup/Shutdown Events
# ---------------------------
@app.on_event("startup")
async def startup_event():
    logger.info("[START] Starting Mini Knowledge Assistant API...")
    logger.info("FastAPI application initialized successfully")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("[STOP] Shutting down Mini Knowledge Assistant API...")
