# StrictDoc AI

A local, closed-domain document question-answering assistant built with Python, Ollama, and ChromaDB. It retrieves relevant passages from your documents and only asks the language model to answer when the best match passes a configurable similarity threshold.

## Features

- Ingests `.txt`, `.md`, and `.pdf` files from `docs/`.
- Splits documents into overlapping chunks and stores their embeddings in a local ChromaDB database.
- Uses a distance threshold to refuse questions that are outside the indexed documents.
- Includes source filenames and chunk numbers for retrieved passages.
- Runs the embedding and chat models locally through Ollama.

## Requirements

- Python 3.9 or later
- [Ollama](https://ollama.com/) installed and running
- Ollama models:
  - `nomic-embed-text` for embeddings
  - `llama3.2` for answer generation

Python package dependencies and their versions are listed in [`requirements.txt`](requirements.txt).

## Setup

1. Clone the repository and enter its directory:

   ```bash
   git clone <your-repository-url>
   cd <repository-directory>
   ```

2. Install Ollama on Ubuntu and verify it:

   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama --version
   sudo systemctl enable --now ollama
   systemctl status ollama --no-pager
   ```

   The installer sets up Ollama; the `systemctl` commands enable and start its service and show its status.

3. Pull the embedding and chat models:

   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```

4. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Linux/macOS:

   ```bash
   source .venv/bin/activate
   ```

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

5. Install the Python dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

6. Add your `.txt`, `.md`, or `.pdf` documents to `docs/`.

7. Index the documents:

   ```bash
   python ingest.py
   ```

8. Start the chat:

   ```bash
   python main.py
   ```

Type `exit` or `quit` to end the chat. Run ingestion again after adding or editing documents; each ingestion rebuilds the collection.

## Configuration

Edit [`config.py`](config.py) to change:

- The Ollama embedding and chat model names
- Chunk size and overlap
- Number of retrieved chunks (`TOP_K`)
- Relevance cutoff (`DISTANCE_THRESHOLD`)
- The refusal message

The ChromaDB data is stored locally in `chroma_db/` and is excluded from Git.

## How it works

1. `ingest.py` extracts text, normalizes whitespace, creates overlapping chunks, and stores their embeddings and source metadata in ChromaDB.
2. `retriever.py` embeds each query and retrieves the closest chunks. If the best cosine distance exceeds the configured threshold, retrieval is blocked.
3. `generator.py` sends the matching passages and question to Ollama with instructions to answer only from the provided context.
4. `main.py` runs the interactive command-line chat loop.

## Limitations

- The threshold is a simple retrieval filter, not a guarantee that every generated answer is correct or fully grounded.
- Results depend on document quality, chunking, the selected models, and the threshold configured for your data.
- The app expects the ChromaDB collection to exist, so run `python ingest.py` before `python main.py`.

## Privacy reminder

Review all documents in `docs/` before publishing or sharing this repository. Only include documents you are authorized to distribute; replace private or operational content with synthetic examples where appropriate.
