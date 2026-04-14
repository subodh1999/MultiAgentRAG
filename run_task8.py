import json
import os
from src.agents.retriever_agent import RetrieverAgent
from src.agents.retriever_experiment_agent import RetrieverExperimentAgent
from src.agents.visualizer_agent import VisualizerAgent

# --- This is the query from Task 4 that failed ---
TEST_QUERY = "Which policy areas do OECD, IMF, and WHO all highlight as critical for post-pandemic resilience and productivity growth?"

# --- Define constants ---
COMPARISON_JSON_FILE = "results/retrieval_comparison.json"
COMPARISON_PLOT_FILE = "results/retrieval_plot.png"

def main():
    print("--- Starting Task 8: Advanced Retrieval Experiment ---")
    
    # 1. Initialize agents
    try:
        baseline_agent = RetrieverAgent()
        baseline_agent.load_sparse_index()
    except Exception as e:
        print(f"Error loading baseline agent: {e}")
        print("Please run `python run_task3_indexing.py` first.")
        return
        
    advanced_agent = RetrieverExperimentAgent(baseline_agent)
    visualizer_agent = VisualizerAgent()
    
    # --- 2. Run BASELINE search ---
    print("\n--- Running Baseline (Task 3) Retriever ---")
    baseline_results = baseline_agent.hybrid_search(TEST_QUERY, alpha=0.5, top_k=5)
    
    print("\nBaseline Top 3 Results:")
    for i, res in enumerate(baseline_results['results'][:3]):
        print(f"  {i+1}. {res['text'][:100]}... (Score: {res['score']:.4f})")

    # --- 3. Run ADVANCED search ---
    print("\n--- Running Advanced (Task 8) Retriever ---")
    advanced_results_data = advanced_agent.search(TEST_QUERY, top_k_final=5, top_k_candidates=25)
    
    print("\nAdvanced Top 3 Results:")
    for i, res in enumerate(advanced_results_data['results'][:3]):
        print(f"  {i+1}. {res['text'][:100]}... (Score: {res['cross_encoder_score']:.4f})")
        
    # --- 4. Save comparison metrics ---
    comparison_data = {
        "query": TEST_QUERY,
        "baseline_top_5_ids": [res['id'] for res in baseline_results['results']],
        "advanced_top_5_ids": [res['id'] for res in advanced_results_data['results']],
        
        # Convert all scores to standard python float
        "baseline_top_5_scores": [float(res['score']) for res in baseline_results['results']],
        "advanced_top_5_scores": [float(res['cross_encoder_score']) for res in advanced_results_data['results']]
    }
    
    try:
        with open(COMPARISON_JSON_FILE, 'w', encoding='utf-8') as f:
            json.dump(comparison_data, f, indent=4)
        print(f"\nSuccessfully saved comparison metrics to {COMPARISON_JSON_FILE}")
    except Exception as e:
        print(f"Error saving comparison: {e}")

    # --- 5. Generate Comparison Plot ---
    visualizer_agent.plot_retrieval_comparison(comparison_data, COMPARISON_PLOT_FILE)

    print("\n--- Task 8 Complete ---")

if __name__ == "__main__":
    main()