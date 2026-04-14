import requests
from typing import List, Dict, Any

class DebateAgent:
    """
    A generic agent for the debate, powered by a specific persona (system prompt).
    """
    
    def __init__(self, model: str = "mistral:7b", persona: str = ""):
        self.model = model
        self.ollama_endpoint = "http://localhost:11434/api/chat"
        self.persona = persona

    def _format_context(self, documents: List[Dict[str, Any]]) -> str:
        """Helper to format documents into a context string."""
        context = ""
        for doc in documents:
            context += f"--- Context from: {doc['source']}, Page: {doc['page']} ---\n"
            context += doc['text']
            context += "\n---------------------------------------------------\n\n"
        return context

    def run(self, topic: str, history: List[str], documents: List[Dict[str, Any]] = None) -> str:
        """
        Runs the agent to generate an argument.
        
        Args:
            topic: The initial draft summary to debate.
            history: The list of arguments so far.
            documents: (Optional) The original source documents.
        """
        print(f"DebateAgent ({self.persona.split()[0]}): Running...")
        
        # Format the history
        history_str = "\n".join(history)
        
        user_message = (
            f"Here is the policy brief to analyze:\n--- BRIEF ---\n{topic}\n--- END BRIEF ---\n\n"
            f"Here is the debate history so far:\n--- HISTORY ---\n{history_str}\n--- END HISTORY ---\n\n"
        )
        
        # --- NEW LOGIC ---
        # If documents are provided (for the consensus agent), add them.
        if documents:
            formatted_context = self._format_context(documents)
            user_message += (
                "Use the following original source documents to write your final brief. "
                "You MUST base your brief on this context and cite it rigorously.\n\n"
                f"--- ORIGINAL CONTEXT ---\n{formatted_context}\n--- END CONTEXT ---"
            )
        else:
            user_message += (
                "Please provide your analysis based on your persona. "
                "Be critical and specific. Do not be overly verbose."
            )
        # --- END NEW LOGIC ---
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.persona},
                {"role": "user", "content": user_message}
            ],
            "stream": False
        }

        try:
            response = requests.post(self.ollama_endpoint, json=payload)
            response.raise_for_status()
            response_json = response.json()
            return response_json['message']['content']
        except Exception as e:
            print(f"DebateAgent Error: {e}")
            return f"Error: {e}"

# --- Define the specific personas ---

def get_pro_agent(model: str = "mistral:7b") -> DebateAgent:
    """Returns an agent that argues *for* the policy."""
    return DebateAgent(
        model=model,
        persona="You are an optimistic social policy advisor. "
                "Your goal is to find the **positive aspects, opportunities, and benefits** "
                "of the provided policy brief. Be constructive and supportive."
    )

def get_con_agent(model: str = "mistral:7b") -> DebateAgent:
    """Returns an agent that argues *against* the policy."""
    return DebateAgent(
        model=model,
        persona="You are a skeptical economist. "
                "Your goal is to find the **risks, flaws, hidden costs, and potential negative impacts** "
                "of the provided policy brief. Be critical and rigorous."
    )

def get_consensus_agent(model: str = "mistral:7b") -> DebateAgent:
    """Returns an agent that synthesizes the debate into a final brief."""
    return DebateAgent(
        model=model,
        persona="You are a senior policy editor. Your job is to synthesize all viewpoints "
                "(the original draft, the 'pro' argument, and the 'con' argument) "
                "into a final, balanced, and comprehensive policy brief.\n\n"
                "**CRITICAL:** You MUST base your final brief *only* on the provided original source context. "
                "Use the debate history to guide *what* topics to include, but use the "
                "original context to get the *facts*. "
                "You MUST cite every single piece of information you use by referencing its source "
                "in the format [src: file.pdf, p.X]."
    )
