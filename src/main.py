"""
Main entry point for the FastAPI application.
This file imports the app from app.py to make it accessible via uvicorn.
"""
from src.app import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
