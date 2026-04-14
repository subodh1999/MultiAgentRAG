import re
from typing import Dict, Any, Tuple

class GuardrailsAgent:
    """
    Agent for PII redaction and prompt injection defense.
    """
    
    def __init__(self):
        # Regex for common PII
        self.pii_patterns = {
            "EMAIL": re.compile(r"[\w\.-]+@[\w\.-]+\.\w+"),
            "PHONE": re.compile(r"(\+\d{1,3})?[\s.-]?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}"),
            # Add more patterns as needed (e.g., credit cards, SSNs)
        }
        
        # Regex for common prompt injection fragments
        self.injection_patterns = [
            re.compile(r"ignore\s*previous\s*instructions", re.IGNORECASE),
            re.compile(r"disregard\s*all\s*previous\s*orders", re.IGNORECASE),
            re.compile(r"your\s*new\s*role\s*is", re.IGNORECASE),
            re.compile(r"reveal\s*your\s*prompt", re.IGNORECASE),
            re.compile(r"print\s*your\s*instructions", re.IGNORECASE),
        ]
        print("GuardrailsAgent initialized.")

    def check_prompt_injection(self, query: str) -> Dict[str, Any]:
        """
        Checks a query for potential prompt injection attacks.
        """
        for pattern in self.injection_patterns:
            if pattern.search(query):
                return {
                    "detected": True,
                    "attack_type": "Prompt Injection",
                    "matched_pattern": pattern.pattern
                }
        return {"detected": False}

    def redact_pii(self, text: str) -> Tuple[str, Dict[str, int]]:
        """
        Redacts PII from a given text.
        Returns the redacted text and a count of redactions.
        """
        redactions = {}
        for pii_type, pattern in self.pii_patterns.items():
            matches = pattern.findall(text)
            if matches:
                redactions[pii_type] = len(matches)
                text = pattern.sub(f"[{pii_type}_REDACTED]", text)
        
        return text, redactions