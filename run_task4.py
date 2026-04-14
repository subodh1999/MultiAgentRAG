import json
import os
from src.agents.planner_agent import PlannerAgent

# Define constants
OUTPUT_DIR = "results"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "plan.json")

# A good, complex, multilingual test query
TEST_QUERY = (
    "Which policy areas do OECD, IMF, and WHO all highlight as critical for post-pandemic resilience and productivity growth?"
)

def main():
    print("--- Starting Task 4: Planning & Multilingual Query Routing ---")
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Initialize Agent
    agent = PlannerAgent()
    
    # 2. Run Planning
    plan = agent.plan_query(TEST_QUERY)
    
    # --- Display plan in terminal ---
    print("\n--- Generated Query Plan ---")
    print(f"Original: {plan['original_query']}")
    print(f"Language: {plan['language']}")
    print("Sub-queries:")
    for q in plan['sub_queries']:
        print(f"  - {q}")
        
    # 3. Save Output
    print(f"\n[Phase 3: Saving Output]")
    try:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(plan, f, indent=4)
        print(f"Successfully saved query plan to {OUTPUT_FILE}")
    except Exception as e:
        print(f"Error saving output to JSON: {e}")
        
    print("\n--- Task 4 Complete ---")

if __name__ == "__main__":
    main()