#!/usr/bin/env python3
"""
Gradio UI main entrypoint for the Offline Document Assistant.
"""

import os
import logging
import gradio as gr

from ingest import ingest_pdf
from retriever import retrieve_context, format_context, get_collection
from llm import stream_response, check_ollama_running

# Configure logging
logging.basicConfig(
    filename='app.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def get_ingested_files() -> str:
    """Retrieve a newline‑separated list of unique source filenames from ChromaDB."""
    try:
        collection = get_collection()
        results = collection.get(include=["metadatas"])
        if not results or not results["metadatas"]:
            return "No documents ingested yet."
        files = {meta["source_file"] for meta in results["metadatas"]}
        return "\n".join(sorted(files))
    except Exception as e:
        logger.error(f"Error getting ingested files: {e}")
        return "No documents ingested yet."

def clear_documents():
    """Delete the ChromaDB collection, effectively clearing all persisted documents."""
    try:
        from config import CHROMA_DB_PATH, COLLECTION_NAME
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        client.delete_collection(name=COLLECTION_NAME)
        return "No documents ingested yet."
    except Exception as e:
        logger.error(f"Error clearing documents: {e}")
        return f"Error clearing documents: {str(e)}"

def process_ingestion(files):
    """Ingest a list of uploaded PDF files and update the displayed file list."""
    if not files:
        yield "Please select files to upload."
        return
    for i, file in enumerate(files):
        yield f"Processing {i+1}/{len(files)}: {os.path.basename(file.name)}..."
        res = ingest_pdf(file.name)
        logger.info(res)
    yield get_ingested_files()

def chat_interface(question: str, history):
    """RAG pipeline: retrieve context, call LLM, stream the answer, and show sources.

    The history is a list of dictionaries with ``role`` ("user" or "assistant")
    and ``content`` keys, which is the format required by Gradio 6+.
    """
    try:
        if not question.strip():
            yield history, ""
            return

        # Ensure we have documents
        if get_ingested_files() == "No documents ingested yet.":
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": "Please upload and ingest documents first."})
            yield history, ""
            return

        # Retrieve relevant chunks
        logger.info(f"Retrieving context for: {question}")
        results = retrieve_context(question)
        context, sources = format_context(results)

        history.append({"role": "user", "content": question})

        if not context:
            history.append({"role": "assistant", "content": "I couldn't find any relevant information in the uploaded documents."})
            yield history, ""
            return

        # Placeholder for the assistant response
        history.append({"role": "assistant", "content": ""})
        response_text = ""
        for token in stream_response(question, context):
            response_text += token
            history[-1]["content"] = response_text
            source_md = "**Sources:**\n" + "\n".join([f"- {s}" for s in sources]) if sources else ""
            yield history, source_md
    except Exception as e:
        logger.error(f"Error in chat_interface: {e}", exc_info=True)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": f"⚠️ Internal Error: {e}"})
        yield history, ""

# -------------------------------------------------------------------
# UI layout (compatible with Gradio 6.x)
# -------------------------------------------------------------------
with gr.Blocks(title="Offline Document Assistant") as demo:
    gr.Markdown("#  Offline Document Assistant")

    if not check_ollama_running():
        gr.Markdown("### ⚠️ WARNING: Ollama is not running. Please start Ollama server.", visible=True)

    with gr.Row():
        # Left sidebar
        with gr.Column(scale=1):
            file_upload = gr.File(label="Upload PDFs", file_types=[".pdf"], file_count="multiple")
            ingest_btn = gr.Button("Ingest Documents", variant="primary")
            doc_list = gr.Textbox(label="Ingested Documents", value=get_ingested_files(), interactive=False, lines=10)
            clear_docs_btn = gr.Button("Clear All Documents", variant="stop")
        # Main chat area
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="Document Assistant", height=600)
            msg = gr.Textbox(label="Ask a question...", placeholder="What does the document say about...?")
            with gr.Row():
                send_btn = gr.Button("Send", variant="primary")
                clear_chat_btn = gr.Button("Clear Chat")
            source_display = gr.Markdown(label="Sources")

    # Event bindings
    ingest_btn.click(process_ingestion, inputs=[file_upload], outputs=[doc_list])
    clear_docs_btn.click(clear_documents, outputs=[doc_list])

    def submit_question(q, h):
        for result in chat_interface(q, h):
            yield result

    msg.submit(submit_question, [msg, chatbot], [chatbot, source_display])
    msg.submit(lambda: "", None, msg)
    send_btn.click(submit_question, [msg, chatbot], [chatbot, source_display])
    send_btn.click(lambda: "", None, msg)
    clear_chat_btn.click(lambda: [], None, chatbot)
    clear_chat_btn.click(lambda: "", None, source_display)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())