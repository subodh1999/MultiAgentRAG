import requests
import json
from typing import List, Dict, Any

class SummarizerAgent:
    """
    Agent for synthesizing a draft policy brief from retrieved documents.
    Uses a local LLM via Ollama.
    """
    
    def __init__(self, model: str = "mistral:7b"):
        self.model = model
        self.ollama_endpoint = "http://localhost:11434/api/chat"
        print(f"SummarizerAgent initialized with local model '{self.model}'.")

        self.system_prompt = (
            "You are a professional policy researcher. Your task is to write a concise, factual summary "
            "based *only* on the provided context. Do not add any information not present in the text."
            "\n\n**CRITICAL:** You MUST cite every single piece of information you use by referencing its source "
            "in the format [src: file.pdf, p.X].\n\n"
            "Example: 'The policy states that risks are minimal [src: oecd_report.pdf, p.2], "
            "but financial impacts could be high [src: imf_working_paper.pdf, p.5].'"
        )

    def _format_context(self, documents: List[Dict[str, Any]]) -> str:
        """Formats the retrieved documents into a single string for the LLM."""
        context = ""
        for doc in documents:
            # We assume 'doc' is a dictionary with 'text', 'source', and 'page'
            context += f"--- Context from: {doc['source']}, Page: {doc['page']} ---\n"
            context += doc['text']
            context += "\n---------------------------------------------------\n\n"
        return context

    def summarize(self, query: str, documents: List[Dict[str, Any]]) -> str:
        """
        Generates a cited summary for the given query and documents.
        """
        print(f"SummarizerAgent: Generating draft for query: '{query}'")
        
        formatted_context = self._format_context(documents)
        user_message = (
            f"Please generate a summary for the query: '{query}'\n\n"
            "Use only the following context:\n\n"
            f"{formatted_context}"
        )
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message}
            ],
            "stream": False
        }

        try:
            response = requests.post(self.ollama_endpoint, json=payload)
            response.raise_for_status()
            
            response_json = response.json()
            draft_summary = response_json['message']['content']
            
            print("SummarizerAgent: Draft summary generated successfully.")
            return draft_summary
            
        except requests.exceptions.ConnectionError:
            print("SummarizerAgent Error: Could not connect to Ollama.")
            return "Error: Could not connect to Ollama. Please ensure it is running."
        except Exception as e:
            print(f"SummarizerAgent Error: {e}")
            return f"Error during summarization: {e}"