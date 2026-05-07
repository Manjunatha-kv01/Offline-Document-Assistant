"""
Ollama integration for generating LLM responses with context.
"""

import requests
import ollama
from typing import Generator
from config import OLLAMA_MODEL, OLLAMA_BASE_URL

def check_ollama_running() -> bool:
    """
    Checks if the local Ollama server is reachable.
    
    Returns:
        bool: True if reachable, False otherwise.
    """
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        return response.status_code == 200
    except Exception:
        return False

def build_prompt(context: str, question: str) -> str:
    """
    Constructs the RAG prompt using the specific template.
    
    Args:
        context (str): Retrieved context text.
        question (str): User's question.
        
    Returns:
        str: Formatted prompt.
    """
    return f"""You are a helpful document assistant. Answer the user's question using ONLY the context provided below. If the answer is not in the context, say "I couldn't find that in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""

def stream_response(question: str, context: str) -> Generator[str, None, None]:
    """
    Streams the response from the local Ollama LLM.
    
    Args:
        question (str): User's question.
        context (str): Context for retrieval-augmented generation.
        
    Yields:
        str: Real-time response tokens.
    """
    if not check_ollama_running():
        yield f"Error: Ollama server is not running at {OLLAMA_BASE_URL}. Please start Ollama and try again."
        return

    prompt = build_prompt(context, question)
    
    try:
        stream = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            stream=True,
        )
        for chunk in stream:
            if 'message' in chunk and 'content' in chunk['message']:
                yield chunk['message']['content']
    except Exception as e:
        yield f"Error calling Ollama: {str(e)}"
