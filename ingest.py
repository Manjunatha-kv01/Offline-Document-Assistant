"""
PDF ingestion pipeline for extracting, chunking, embedding, and storing document data.
"""

import os
import re
import fitz  # PyMuPDF
import pdfplumber
import tiktoken
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MAX_FILE_SIZE_MB
)

def extract_text_from_pdf(file_path: str) -> List[Dict[str, Any]]:
    """
    Extracts text from a PDF file page-by-page.
    
    Args:
        file_path (str): Path to the PDF file.
        
    Returns:
        List[Dict[str, Any]]: A list of dictionaries containing page_num and text.
        
    Raises:
        ValueError: If the PDF is empty or cannot be read.
    """
    pages = []
    
    # Try PyMuPDF (fitz) first
    try:
        doc = fitz.open(file_path)
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            if text:
                pages.append({"page_num": i + 1, "text": text})
        doc.close()
    except Exception:
        # Fallback to pdfplumber
        try:
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text and text.strip():
                        pages.append({"page_num": i + 1, "text": text.strip()})
        except Exception as e:
            raise ValueError(f"Failed to extract text from PDF: {str(e)}")

    if not pages:
        raise ValueError("The uploaded PDF appears to be empty or contains no extractable text.")
    
    return pages

def chunk_text(pages: List[Dict[str, Any]], source_file: str) -> List[Dict[str, Any]]:
    """
    Splits text into overlapping chunks based on token count.
    
    Args:
        pages (List[Dict[str, Any]]): Extracted pages with text.
        source_file (str): Name of the source file.
        
    Returns:
        List[Dict[str, Any]]: List of chunks with metadata.
    """
    encoding = tiktoken.get_encoding("cl100k_base")
    chunks = []
    chunk_index = 0
    
    # Combined text with page mapping
    all_sentences = []
    for page in pages:
        # Simple sentence splitting using regex
        sentences = re.split(r'(?<=[.!?])\s+', page["text"])
        for sentence in sentences:
            if sentence.strip():
                all_sentences.append({
                    "text": sentence.strip(),
                    "page_num": page["page_num"]
                })

    current_chunk_sentences = []
    current_token_count = 0
    
    for sentence_data in all_sentences:
        sentence_tokens = len(encoding.encode(sentence_data["text"]))
        
        # If adding this sentence exceeds chunk size, save current chunk and start new one with overlap
        if current_token_count + sentence_tokens > CHUNK_SIZE and current_chunk_sentences:
            chunk_text_str = " ".join([s["text"] for s in current_chunk_sentences])
            chunks.append({
                "text": chunk_text_str,
                "source_file": source_file,
                "page_number": current_chunk_sentences[0]["page_num"],
                "chunk_index": chunk_index
            })
            chunk_index += 1
            
            # Create overlap: keep last few sentences that fit within CHUNK_OVERLAP
            overlap_sentences = []
            overlap_tokens = 0
            for s in reversed(current_chunk_sentences):
                s_tokens = len(encoding.encode(s["text"]))
                if overlap_tokens + s_tokens <= CHUNK_OVERLAP:
                    overlap_sentences.insert(0, s)
                    overlap_tokens += s_tokens
                else:
                    break
            
            current_chunk_sentences = overlap_sentences
            current_token_count = overlap_tokens

        current_chunk_sentences.append(sentence_data)
        current_token_count += sentence_tokens

    # Last chunk
    if current_chunk_sentences:
        chunk_text_str = " ".join([s["text"] for s in current_chunk_sentences])
        chunks.append({
            "text": chunk_text_str,
            "source_file": source_file,
            "page_number": current_chunk_sentences[0]["page_num"],
            "chunk_index": chunk_index
        })

    return chunks

_MODEL_CACHE = None

def get_embed_model():
    """
    Retrieves the cached SentenceTransformer model.
    """
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = SentenceTransformer(EMBED_MODEL)
    return _MODEL_CACHE

def embed_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generates embeddings for each chunk using sentence-transformers.
    
    Args:
        chunks (List[Dict[str, Any]]): List of text chunks.
        
    Returns:
        List[Dict[str, Any]]: Chunks with 'embedding' field populated.
    """
    model = get_embed_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts)
    
    for i, chunk in enumerate(chunks):
        chunk["embedding"] = embeddings[i].tolist()
        
    return chunks

def store_in_chroma(chunks: List[Dict[str, Any]]) -> None:
    """
    Stores chunks and embeddings in a persistent ChromaDB collection.
    
    Args:
        chunks (List[Dict[str, Any]]): Embedded chunks.
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    
    ids = [f"{c['source_file']}_chunk_{c['chunk_index']}" for c in chunks]
    metadatas = [{
        "source_file": c["source_file"],
        "page_number": c["page_number"],
        "chunk_index": c["chunk_index"]
    } for c in chunks]
    documents = [c["text"] for c in chunks]
    embeddings = [c["embedding"] for c in chunks]
    
    collection.upsert(
        ids=ids,
        metadatas=metadatas,
        documents=documents,
        embeddings=embeddings
    )

def ingest_pdf(file_path: str) -> str:
    """
    Full pipeline to ingest a PDF file into the vector store.
    
    Args:
        file_path (str): Path to the PDF file.
        
    Returns:
        str: Status message.
    """
    file_name = os.path.basename(file_path)
    
    # Size check
    if os.path.getsize(file_path) > MAX_FILE_SIZE_MB * 1024 * 1024:
        return f"Error: {file_name} exceeds the {MAX_FILE_SIZE_MB}MB limit."
    
    try:
        pages = extract_text_from_pdf(file_path)
        chunks = chunk_text(pages, file_name)
        embedded_chunks = embed_chunks(chunks)
        store_in_chroma(embedded_chunks)
        return f"Successfully ingested {file_name} ({len(chunks)} chunks)."
    except Exception as e:
        return f"Error ingesting {file_name}: {str(e)}"
