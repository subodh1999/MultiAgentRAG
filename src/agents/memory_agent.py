import json
import os
from datetime import datetime
from typing import List, Dict, Any

class MemoryAgent:
    """
    Agent for persisting and logging pipeline parameters and results.
    """
    
    def __init__(self, log_file: str = "results/run_log.json"):
        self.log_file = log_file
        self.log = self._load_log()
        print(f"MemoryAgent initialized. Logging to {self.log_file}")

    def _load_log(self) -> List[Dict[str, Any]]:
        """Loads the existing log file or creates an empty list."""
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except json.JSONDecodeError:
                return []
        return []

    def log_run(self, run_data: Dict[str, Any]):
        """
        Logs a new run's data, including parameters and metrics.
        
        Args:
            run_data (Dict): A dictionary containing all data for this run.
                             Expected keys: 'alpha', 'k', 'latency', 'metrics'
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "params": {
                "alpha": run_data.get("alpha"),
                "k": run_data.get("k")
            },
            "performance": {
                "latency_ms": run_data.get("latency_ms"),
                "confidence": run_data.get("confidence"), # Using entailment_rate as confidence
                "alignment_rate": run_data.get("alignment_rate")
            },
            "verification_metrics": run_data.get("metrics", {})
        }
        
        self.log.append(log_entry)
        
        try:
            with open(self.log_file, 'w', encoding='utf-8') as f:
                json.dump(self.log, f, indent=4)
            print(f"MemoryAgent: Successfully logged new run.")
        except Exception as e:
            print(f"MemoryAgent Error: Could not save log file: {e}")

    def get_log(self) -> List[Dict[str, Any]]:
        """Returns the entire run log."""
        return self.log