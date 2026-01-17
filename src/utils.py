def query_llm(rag_pipeline, query_text):
    result = rag_pipeline.run(query_text)
    return result
