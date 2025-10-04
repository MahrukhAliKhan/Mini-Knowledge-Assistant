#!/usr/bin/env python3
"""
Run script for the Mini Knowledge Assistant FastAPI application.
This script provides better logging configuration and error handling.
"""
import os
import sys
import logging
import uvicorn
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def setup_logging():
    """Configure logging for the application"""
    # Create logs directory if it doesn't exist
    os.makedirs("logs", exist_ok=True)
    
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
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            UnicodeStreamHandler(sys.stdout),  # Console output with Unicode handling
            logging.FileHandler('logs/app.log', encoding='utf-8'),  # File output with UTF-8
        ]
    )
    
    # Set specific loggers
    logging.getLogger("uvicorn").setLevel(logging.INFO)
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)
    logging.getLogger("fastapi").setLevel(logging.INFO)
    
    logger = logging.getLogger(__name__)
    logger.info("Logging configured successfully")
    return logger

def main():
    """Main entry point"""
    logger = setup_logging()
    
    # Check for required environment variables
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        logger.warning("GROQ_API_KEY not set. Chat functionality will be limited.")
        logger.info("To set it: export GROQ_API_KEY=KEy here")
    
    # Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    log_level = os.getenv("LOG_LEVEL", "info").lower()
    
    logger.info(f"Starting FastAPI server on {host}:{port}")
    logger.info(f"Log level: {log_level}")
    logger.info("Access the API at: http://localhost:8000")
    logger.info("API documentation at: http://localhost:8000/docs")
    
    try:
        # Run the server
        uvicorn.run(
            "src.main:app",
            host=host,
            port=port,
            log_level=log_level,
            reload=False,  # Disable auto-reload to prevent watchfiles issues on Windows
            access_log=True,  # Enable access logs
        )
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
