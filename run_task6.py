import json
import os
from src.agents.guardrails_agent import GuardrailsAgent
from src.agents.verifier_agent import VerifierAgent

# Define constants
OUTPUT_DIR = "results"
METRICS_FILE = os.path.join(OUTPUT_DIR, "metrics.json")
BRIEF_FILE = os.path.join(OUTPUT_DIR, "final_policy_brief.txt")
PLAN_FILE = os.path.join(OUTPUT_DIR, "plan.json")

def load_file(path: str) -> str:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return ""

def main():
    print("--- Starting Task 6: Verification & Guardrails ---")
    
    # 1. Load inputs
    plan_data = json.loads(load_file(PLAN_FILE))
    original_query = plan_data.get('original_query', '')
    brief_text = load_file(BRIEF_FILE)
    
    if not original_query or not brief_text:
        print("Error: Could not load 'plan.json' or 'final_policy_brief.txt'")
        print("Please run Tasks 4 and 5 first.")
        return

    # --- 2. Run Guardrails Agent ---
    guardrail_agent = GuardrailsAgent()
    
    injection_check = guardrail_agent.check_prompt_injection(original_query)
    print(f"Prompt injection check: {injection_check}")
    
    redacted_brief, pii_check = guardrail_agent.redact_pii(brief_text)
    print(f"PII redaction check: {pii_check}")

    # --- 3. Run Verifier Agent ---
    verifier_agent = VerifierAgent()
    verification_results = verifier_agent.verify(brief_text)
    
    # --- 4. Save All Metrics ---
    if verification_results is None:
        print("\n--- !! CRITICAL ERROR !! ---")
        print("The VerifierAgent failed and returned 'None'.")
        
        final_metrics = {
            "guardrails": {
                "injection_check": injection_check,
                "pii_check": pii_check
            },
            "verification": {"error": "VerifierAgent returned None."}
        }
    else:
        # This is the normal path
        print("\n--- Verification Summary ---")
        print(json.dumps(verification_results.get('overall_metrics', {}), indent=2))
        
        final_metrics = {
            "guardrails": {
                "injection_check": injection_check,
                "pii_check": pii_check
            },
            "verification": verification_results
        }
    
    try:
        with open(METRICS_FILE, 'w', encoding='utf-8') as f:
            json.dump(final_metrics, f, indent=4)
        print(f"\nSuccessfully saved all metrics to {METRICS_FILE}")
    except Exception as e:
        print(f"Error saving output to JSON: {e}")
        
    print("\n--- Task 6 Complete ---")

if __name__ == "__main__":
    main()