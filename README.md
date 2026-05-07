# Offline Document Assistant

A fully local, offline-first PDF chatbot built with RAG (Retrieval-Augmented Generation).
This application allows you to chat with your documents without any internet connection, ensuring data privacy and local control.
It uses Ollama for the LLM, ChromaDB for vector storage, and Sentence Transformers for embeddings.

## Prerequisites

- **Python**: version 3.10 or higher.
- **Ollama**: Installed and running on your machine. [Download Ollama here](https://ollama.com).

## Architecture

```text
PDF Files -> [ingest.py] -> [ChromaDB]
                              ^
                              |
[Gradio UI] <-> [retriever.py] <-> [llm.py] (Ollama)
```

## Setup Instructions

1. **Install Ollama**:
   - Download and install from [ollama.com](https://ollama.com).
   - Once installed, pull the required model:
     ```bash
     ollama pull llama3
     ```

2. **Install Dependencies**:
   - Navigate to the project directory and install the required Python packages:
     ```bash
     pip install -r requirements.txt
     ```

3. **Run the Application**:
   - Navigate into the project folder:
     ```bash
     cd offline_doc_assistant
     ```
   - Start the Gradio interface:
     ```bash
     python3 app.py
     ```
   - Open your browser and navigate to `http://localhost:7860`.

## Features

- **Local Ingestion**: PDFs are parsed, chunked, and stored locally in a ChromaDB vector store.
- **RAG Pipeline**: Retrieves relevant context from your documents to answer questions accurately.
- **Streaming Responses**: LLM answers are streamed to the UI in real-time.
- **Source Attribution**: See exactly which file and page the answer came from.
- **Persistence**: Your documents remain available even after restarting the application.

## Troubleshooting

- **Ollama not found**: Ensure the Ollama server is running (usually in your system tray or via the `ollama serve` command).
- **Slow Inference**: Local LLM performance depends on your hardware (CPU/GPU). Smaller models like `mistral` or `phi3` can be used if `llama3` is too slow.
- **Reset Database**: To clear all ingested documents, use the "Clear All Documents" button in the UI or delete the `./chroma_db/` folder.
