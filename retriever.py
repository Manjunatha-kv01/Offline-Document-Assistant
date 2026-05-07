"""
RAG retrieval logic for querying the vector store and formatting context.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple
from config import CHROMA_DB_PATH, COLLECTION_NAME, EMBED_MODEL, TOP_K

def get_collection():
    """
    Retrieves the persistent ChromaDB collection.
    
    Returns:
        chromadb.Collection: The document collection.
    """
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)

_MODEL_CACHE = None

def get_embed_model():
    """
    Retrieves the cached SentenceTransformer model.
    """
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = SentenceTransformer(EMBED_MODEL)
    return _MODEL_CACHE

def retrieve_context(question: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    """
    Embeds the question and retrieves relevant chunks from ChromaDB.
    
    Args:
        question (str): The user's question.
        top_k (int): Number of chunks to retrieve.
        
    Returns:
        List[Dict[str, Any]]: List of retrieved results with metadata.
    """
    model = get_embed_model()
    question_embedding = model.encode([question])[0].tolist()
    
    collection = get_collection()
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )
    
    formatted_results = []
    if results["documents"]:
        for i in range(len(results["documents"][0])):
            formatted_results.append({
                "text": results["documents"][0][i],
                "source_file": results["metadatas"][0][i]["source_file"],
                "page_number": results["metadatas"][0][i]["page_number"],
                "score": results["distances"][0][i] if "distances" in results else None
            })
            
    return formatted_results

def format_context(results: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """
    Formats retrieved chunks into a context string and a list of sources.
    
    Args:
        results (List[Dict[str, Any]]): Retrieved results from retrieve_context.
        
    Returns:
        Tuple[str, List[str]]: Context string and unique source labels.
    """
    if not results:
        return "", []
        
    context_parts = []
    sources = []
    
    for i, res in enumerate(results):
        context_parts.append(f"[{i+1}] {res['text']}")
        source_label = f"{res['source_file']} (Page {res['page_number']})"
        if source_label not in sources:
            sources.append(source_label)
            
    context_string = "\n---\n".join(context_parts)
    return context_string, sources
