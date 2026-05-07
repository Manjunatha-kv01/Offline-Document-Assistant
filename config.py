"""
Configuration constants for the Offline Document Assistant.
"""

import os

# Database and Persistence
CHROMA_DB_PATH = os.path.join(os.getcwd(), "chroma_db")
COLLECTION_NAME = "documents"

# Models
EMBED_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "llama3"
OLLAMA_BASE_URL = "http://localhost:11434"

# RAG Parameters
CHUNK_SIZE = 500       # in tokens
CHUNK_OVERLAP = 50     # in tokens
TOP_K = 5

# File Constraints
MAX_FILE_SIZE_MB = 50
