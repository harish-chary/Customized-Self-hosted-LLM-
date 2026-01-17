from rag_setup import build_rag_pipeline
from utils import query_llm

def main():
    # Build RAG pipeline
    rag_pipeline = build_rag_pipeline(
        docs_path="docs/sample_docs/",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Self-Hosted LLM with RAG ready.")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("Your Question: ")
        if user_input.lower() == "exit":
            break
        response = query_llm(rag_pipeline, user_input)
        print(f"LLM Response:\n{response}\n")

if __name__ == "__main__":
    main()
