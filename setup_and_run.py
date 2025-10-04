#!/usr/bin/env python3
"""
Setup and run script for Dynafy RAG Assessment
This script will help you get the system running properly
"""
import os
import sys
import subprocess
import requests
import time
from pathlib import Path
from dotenv import load_dotenv

def check_requirements():
    """Check if all required packages are installed"""
    print("🔍 Checking requirements...")
    
    try:
        import fastapi
        import sentence_transformers
        import faiss
        import langgraph
        import groq
        import pypdf
        print("✅ All required packages are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def setup_environment():
    """Setup environment variables"""
    print("🔧 Setting up environment...")
    
    env_file = Path(".env")
    if not env_file.exists():
        print("⚠️  .env file not found. Creating template...")
        env_content = """# Groq API Configuration (Required for chat functionality)
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant

# FastAPI Configuration
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=info

# Data Directory
DATA_DIR=./data
"""
        with open(env_file, 'w') as f:
            f.write(env_content)
        print("📝 Created .env template. Please add your Groq API key!")
        return False
    else:
        print("✅ .env file exists")
        # Load environment variables from .env file
        from dotenv import load_dotenv
        load_dotenv()
        return True

def check_groq_key():
    """Check if Groq API key is set"""
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key or groq_key == "your_groq_api_key_here":
        print("⚠️  GROQ_API_KEY not set or using placeholder")
        print("Please set your Groq API key in the .env file")
        return False
    else:
        print("✅ GROQ_API_KEY is configured")
        return True

def start_server():
    """Start the FastAPI server"""
    print("🚀 Starting FastAPI server...")
    
    # Check if server is already running
    try:
        response = requests.get("http://localhost:8000/", timeout=2)
        print("✅ Server is already running")
        return True
    except:
        pass
    
    # Start server in background
    try:
        process = subprocess.Popen([
            sys.executable, "run.py"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        # Wait for server to start
        print("⏳ Waiting for server to start...")
        for i in range(30):  # Wait up to 30 seconds
            try:
                response = requests.get("http://localhost:8000/", timeout=1)
                if response.status_code == 200:
                    print("✅ Server started successfully")
                    return True
            except:
                time.sleep(1)
        
        print("❌ Server failed to start")
        return False
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        return False

def test_system():
    """Test the system functionality"""
    print("🧪 Testing system functionality...")
    
    try:
        # Test health
        response = requests.get("http://localhost:8000/")
        if response.status_code != 200:
            print("❌ Health check failed")
            return False
        
        # Test upload
        sample_doc = Path("sample_docs/sample_document.txt")
        if sample_doc.exists():
            with open(sample_doc, 'rb') as f:
                files = {'file': ('sample_document.txt', f, 'text/plain')}
                response = requests.post("http://localhost:8000/upload", files=files)
            
            if response.status_code == 200:
                print("✅ Upload test passed")
            else:
                print("❌ Upload test failed")
                return False
        else:
            print("⚠️  Sample document not found, skipping upload test")
        
        # Test chat (only if Groq key is set)
        if check_groq_key():
            chat_data = {
                "session_id": "test_session",
                "question": "What are the key features mentioned in the document?"
            }
            response = requests.post("http://localhost:8000/chat", json=chat_data)
            
            if response.status_code == 200:
                print("✅ Chat test passed")
            else:
                print("❌ Chat test failed")
                return False
        else:
            print("⚠️  Skipping chat test (no Groq API key)")
        
        return True
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def main():
    """Main setup and run function"""
    print("🎯 Dynafy RAG Assessment Setup")
    print("=" * 50)
    
    # Load environment variables first
    load_dotenv()
    
    # Step 1: Check requirements
    if not check_requirements():
        return
    
    # Step 2: Setup environment
    env_ok = setup_environment()
    
    # Step 3: Check Groq key
    groq_ok = check_groq_key()
    
    # Step 4: Start server
    if not start_server():
        return
    
    # Step 5: Test system
    if test_system():
        print("\n🎉 System is ready!")
        print("📖 You can now:")
        print("   - Upload documents via POST /upload")
        print("   - Chat via POST /chat")
        print("   - View API docs at http://localhost:8000/docs")
        
        if not groq_ok:
            print("\n⚠️  Note: Chat functionality requires a valid Groq API key")
            print("   Set GROQ_API_KEY in your .env file")
    else:
        print("\n❌ System setup failed")

if __name__ == "__main__":
    main()
