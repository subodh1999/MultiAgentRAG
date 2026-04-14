from src.agents.retriever_agent import RetrieverAgent

def main():
    print("--- Starting Task 3: Indexing ---")
    
    agent = RetrieverAgent()
    
    # Load data from Task 1
    agent.load_documents()
    
    # 1. Build and save the sparse (BM25) index
    agent.build_sparse_index()
    
    # 2. Build and upsert the dense (Pinecone) index
    agent.build_dense_index()
    
    print("\n--- Indexing Complete ---")
    print(f"Sparse index saved to: {agent.bm25_index_path}")
    print(f"Dense index built in Pinecone: '{agent.pinecone_index_name}'")

if __name__ == "__main__":
    main()