import json
from src.agents.retriever_agent import RetrieverAgent

# --- DEFINE YOUR TEST QUERY HERE ---
TEST_QUERY = "Integrate findings from all reports to propose a unified AI-governance framework that balances innovation, employment protection, and health equity. Use advanced RAG retrieval with at least three reasoning hops."

def main():
    print("--- Starting Task 3: Hybrid Search Query ---")
    
    agent = RetrieverAgent()
    
    # Load the pre-built BM25 index from disk
    try:
        agent.load_sparse_index()
    except FileNotFoundError:
        print("Error: BM25 index not found.")
        print("Please run `python run_task3_indexing.py` first.")
        return

    # Run a hybrid search with 50/50 weighting
    search_results = agent.hybrid_search(TEST_QUERY, alpha=0.5, top_k=5)
    
    # --- Display results in terminal ---
    print("\n--- Top 5 Hybrid Search Results ---")
    print(f"\nQuery - {TEST_QUERY}")
    for i, res in enumerate(search_results['results']):
        print(f"\nRank {i+1} (Score: {res['score']:.4f})")
        print(f"Source: {res['source']}, Page: {res['page']}")
        print(f"Text: {res['text'][:250]}...")
    
    # --- Save diagnostics to file ---
    output_file = "results/retrieval_ablation.json"
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(search_results['diagnostics'], f, indent=4)
        print(f"\nSuccessfully saved retrieval diagnostics to {output_file}")
    except Exception as e:
        print(f"Error saving diagnostics: {e}")

    print("\n--- Task 3 Complete ---")

if __name__ == "__main__":
    main()