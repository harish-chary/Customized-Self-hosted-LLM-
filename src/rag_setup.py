from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from doc_loader import load_documents
from transformers import pipeline

def build_rag_pipeline(docs_path, embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
    # Load documents
    docs = load_documents(docs_path)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    # Build FAISS vectorstore
    vectorstore = FAISS.from_texts([d.page_content for d in docs], embeddings)

    # LLM (using HuggingFace pipeline, you can replace with Ollama if desired)
    hf_pipeline = pipeline("text-generation", model="gpt2", max_length=200)
    llm = HuggingFacePipeline(pipeline=hf_pipeline)

    # Retrieval QA chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
    )
    return qa
