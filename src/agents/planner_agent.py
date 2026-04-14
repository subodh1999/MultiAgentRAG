import json
import requests
from langdetect import detect, LangDetectException
from typing import List, Dict, Any

class PlannerAgent:
    """
    Agent for query decomposition and multilingual routing.
    - Detects language (EN/DE).
    - Decomposes complex questions into sub-queries using a local LLM via Ollama.
    """
    
    def __init__(self, model: str = "mistral:7b"):
        self.model = model
        self.ollama_endpoint = "http://localhost:11434/api/chat"
        print(f"PlannerAgent initialized with local model '{self.model}' at {self.ollama_endpoint}")

       
        self.decomposition_prompt = (
            "You are an expert query decomposition assistant. "
            "Your task is to break down a single complex user query into a simple list of 3-5 sub-queries. "
            "Each sub-query must be a self-contained string. "
            "Respond ONLY with a valid JSON array (a list of strings). "
            "Do not respond with a JSON object (key-value pairs). Do not add any commentary."
        )
       

    def detect_language(self, query: str) -> str:
        """
        Detects the language of the query.
        """
        try:
            lang = detect(query)
            if lang in ['en', 'de']:
                return lang
            else:
                return 'unsupported'
        except LangDetectException:
            return 'unknown'

    def decompose_query(self, query: str) -> List[str]:
        """
        Decomposes the complex query into sub-queries using a local LLM.
        """
        print(f"Decomposing query with {self.model}: '{query}'")
        
        payload = {
            "model": self.model,
            "format": "json",  # Ask Ollama to force JSON
            "messages": [
                {"role": "system", "content": self.decomposition_prompt},
                {"role": "user", "content": query}
            ],
            "stream": False
        }

        try:
            response = requests.post(self.ollama_endpoint, json=payload)
            response.raise_for_status() 
            
            response_json = response.json()
            content = response_json['message']['content']
            
            # The 'content' is a string *containing* JSON, so we load it
            sub_queries = json.loads(content)
            
            # Check if it's a list of strings
            if isinstance(sub_queries, list) and all(isinstance(q, str) for q in sub_queries):
                print(f"Decomposition successful: {sub_queries}")
                return sub_queries
            else:
                print(f"Error: LLM returned wrong JSON format. Got: {type(sub_queries)}")
                # If it's an object, try to salvage it by taking the values
                if isinstance(sub_queries, dict):
                    print("Attempting to salvage by taking object values...")
                    salvaged_queries = list(sub_queries.values())
                    if all(isinstance(q, str) for q in salvaged_queries):
                        return salvaged_queries
                
                # Fallback
                print("Fallback: Using original query.")
                return [query]
            
        except requests.exceptions.ConnectionError:
            print("\n--- Ollama Connection Error ---")
            print("Please make sure Ollama is running.")
            return [query]
        except Exception as e:
            print(f"Error during LLM decomposition: {e}")
            return [query] # Fallback to the original query

    def plan_query(self, query: str) -> Dict[str, Any]:
        """
        Runs the full planning pipeline for a given query.
        """
        lang = self.detect_language(query)
        sub_queries = self.decompose_query(query)
        
        plan = {
            "original_query": query,
            "language": lang,
            "sub_queries": sub_queries # This will now be a list
        }
        
        return plan