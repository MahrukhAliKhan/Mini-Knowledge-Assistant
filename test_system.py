#!/usr/bin/env python3
"""
Test script for the Dynafy RAG system
"""
import requests
import json
import os
import time

# Configuration
BASE_URL = "http://localhost:8000"
SAMPLE_DOC = "sample_docs/sample_document.txt"

def test_upload():
    """Test document upload functionality"""
    print("[TEST] Testing document upload...")
    
    with open(SAMPLE_DOC, 'rb') as f:
        files = {'file': ('sample_document.txt', f, 'text/plain')}
        response = requests.post(f"{BASE_URL}/upload", files=files)
    
    print(f"Upload response: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_chat():
    """Test chat functionality"""
    print("\n[TEST] Testing chat functionality...")
    
    # Test with a question about the uploaded document
    chat_data = {
        "session_id": "test_session_001",
        "question": "What are the key features of this system?"
    }
    
    response = requests.post(f"{BASE_URL}/chat", json=chat_data)
    print(f"Chat response: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_health():
    """Test API health"""
    print("[TEST] Testing API health...")
    
    response = requests.get(f"{BASE_URL}/")
    print(f"Health response: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def main():
    """Run all tests"""
    print("[START] Starting Dynafy RAG System Tests")
    print("=" * 50)
    
    # Check if server is running
    try:
        test_health()
    except requests.exceptions.ConnectionError:
        print("[ERROR] Server is not running. Please start the server first:")
        print("   python run.py")
        return
    
    print("\n" + "=" * 50)
    
    # Test upload
    if test_upload():
        print("[OK] Upload test passed")
    else:
        print("[ERROR] Upload test failed")
        return
    
    # Wait a moment for indexing
    print("\n[WAIT] Waiting for indexing to complete...")
    time.sleep(2)
    
    # Test chat
    if test_chat():
        print("[OK] Chat test passed")
    else:
        print("[ERROR] Chat test failed")
    
    print("\n" + "=" * 50)
    print("[DONE] Tests completed!")

if __name__ == "__main__":
    main()

