import json
import os
from src.agents.orchestrator import build_graph
from src.agents.retriever_agent import RetrieverAgent

# Define constants
PLAN_FILE = "results/plan.json"
OUTPUT_FILE = "results/final_policy_brief.txt"

def load_json(file_path: str) -> dict:
    """Helper to load JSON data."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return {}

def main():
    print("--- Starting Task 5: Synthesis & Debate Pipeline ---")
    
    # 1. Initialize agents needed for input
    retriever = RetrieverAgent()
    try:
        retriever.load_sparse_index() # Load BM25
    except Exception as e:
        print(f"Error: {e}")
        print("Please run `python run_task3_indexing.py` first.")
        return
        
    # 2. Load the Query Plan from Task 4
    plan = load_json(PLAN_FILE)
    if not plan:
        print(f"Could not load plan from {PLAN_FILE}.")
        print("Please run `python run_task4.py` first.")
        return

    original_query = plan['original_query']
    sub_queries = plan['sub_queries']
    print(f"Loaded plan. Original query: '{original_query}'")
    
    # 3. Retrieve Documents (Run Task 3)
    # We retrieve for *all* sub-queries and combine them
    all_retrieved_docs = []
    retrieved_ids = set() # To avoid duplicates
    
    print(f"Retrieving documents for {len(sub_queries)} sub-queries...")
    for sub_q in sub_queries:
        results = retriever.hybrid_search(sub_q, alpha=0.5, top_k=3)
        for doc in results['results']:
            if doc['id'] not in retrieved_ids:
                all_retrieved_docs.append(doc)
                retrieved_ids.add(doc['id'])
                
    if not all_retrieved_docs:
        print("No documents retrieved. Cannot proceed with debate.")
        return
        
    print(f"Total unique documents retrieved: {len(all_retrieved_docs)}")

    # 4. Build and run the LangGraph
    app = build_graph()
    
    # Define the initial input for the graph
    graph_input = {
        "query": original_query,
        "documents": all_retrieved_docs,
        "debate_history": [] # Start with an empty history
    }
    
    print("\n--- Invoking LangGraph Debate Pipeline ---")
    final_state = app.invoke(graph_input)
    print("--- Pipeline Complete ---")

    # 5. Save the final output
    final_brief = final_state.get('final_brief', 'Error: No final brief generated.')
    
    print(f"\n--- Final Policy Brief ---")
    print(final_brief)
    
    try:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            f.write(f"Query: {original_query}\n\n")
            f.write("--- Final Policy Brief ---\n\n")
            f.write(final_brief)
        print(f"\nSuccessfully saved final brief to {OUTPUT_FILE}")
    except Exception as e:
        print(f"Error saving output: {e}")

    print("\n--- Task 5 Complete ---")

if __name__ == "__main__":
    main()