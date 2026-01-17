# Self-Hosted LLM with RAG (Retrieval-Augmented Generation)

This project implements a **self-hosted large language model (LLM)** with **RAG** using LangChain and FAISS. It allows real-time, contextually accurate responses from a large set of documents.

## Features
- Self-hosted LLM for domain-specific queries
- Retrieval-Augmented Generation with FAISS
- Containerized via Docker for easy deployment
- Optimized for low-latency and iterative fine-tuning
- Handles 10,000+ documents (can scale further)

## Tech Stack
- Python, LangChain, FAISS, HuggingFace Transformers
- Docker for containerization
- Sample embeddings: sentence-transformers/all-MiniLM-L6-v2

## Getting Started
1. Clone repo:
   ```bash
   git clone https://github.com/harish-chary/Customized-Self-hosted-LLM-.git
   cd Customized-Self-hosted-LLM
   ```
2. Install dependencies
   ```pip install -r requirements.txt```
3. Prepare your documents in ```docs/sample_docs/```
4. Run locally:
   ```python src/main.py```
5. Or build docker images:
   ```docker build -t self_hosted_llm_rag .
      docker run -it self_hosted_llm_rag
   ```
## Outputs
- Query responses printed in real-time in console
- Logs can be saved in outputs/logs/
- Processed results stored in outputs/results/
## Notes
- Designed for learning and experimentation
- Easily extendable to integrate Ollama LLM or other local LLMs
- Supports iterative fine-tuning based on user queries
