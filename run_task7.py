import json
import os
from src.agents.memory_agent import MemoryAgent
from src.agents.visualizer_agent import VisualizerAgent # We re-use this agent

# Define constants
METRICS_FILE = "results/metrics.json"
PLOT_DIR = "results/plots/"

def load_json(file_path: str) -> dict:
    """Helper to load JSON data."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return {}

def main():
    print("--- Starting Task 7: Adaptivity & Visualization ---")
    
    # 1. Load the metrics from Task 6
    metrics_data = load_json(METRICS_FILE)
    if not metrics_data:
        print(f"Could not load metrics from {METRICS_FILE}. Please run Task 6.")
        return
    
    # We add a check for the 'error' key, just in case
    verification_metrics = metrics_data.get('verification', {})
    if "error" in verification_metrics:
        print(f"Error in metrics.json: {verification_metrics['error']}")
        print("Please re-run Task 5 and Task 6 with a valid query.")
        return
        
    overall_metrics = verification_metrics.get('overall_metrics', {})
    
    if not overall_metrics:
        print("Metrics file is incomplete. Cannot proceed.")
        return

    # 2. Initialize Agents
    memory_agent = MemoryAgent()
    visualizer_agent = VisualizerAgent()
    
    # 3. Log this run's data
    run_data = {
        "alpha": 0.5,  # From our Task 3 query
        "k": 5,        # From our Task 3 query
        "latency_ms": 15000, # A placeholder value
        "confidence": overall_metrics.get('entailment_rate', 0.0),
        "alignment_rate": overall_metrics.get('alignment_rate', 0.0),
        "metrics": verification_metrics # Log the full metrics dict
    }
    
    memory_agent.log_run(run_data)
    
    # 4. Visualize the log
    # We pass the full log from the memory agent
    visualizer_agent.plot_confidence_trajectory(memory_agent.get_log(), PLOT_DIR)
    
    # --- THIS IS THE MISSING LINE ---
    visualizer_agent.plot_agent_graph(PLOT_DIR)
    
    print("\n--- Task 7 Complete ---")
    print(f"Two new plots have been saved to {PLOT_DIR}")

if __name__ == "__main__":
    main()