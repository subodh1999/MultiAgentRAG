from sentence_transformers.cross_encoder import CrossEncoder
from typing import List, Dict, Any
import torch # Import the torch library
from src.agents.retriever_agent import RetrieverAgent # We import our baseline agent

class RetrieverExperimentAgent:
    """
    Agent for Advanced RAG: Cross-Encoder Reranking.
    
    This agent takes the 'fast' results from the baseline RetrieverAgent
    and uses a 'slow but smart' Cross-Encoder to re-rank them for
    maximum semantic precision.
    """
    
    def __init__(self, retriever_agent: RetrieverAgent):
        self.baseline_retriever = retriever_agent
        
        # We load the powerful Cross-Encoder model and tell it
        # to apply a Sigmoid activation function to its output.
        # This will convert the raw logits into 0-to-1 probabilities.
        print("Loading Cross-Encoder model (cross-encoder/ms-marco-MiniLM-L-6-v2)...")
        self.cross_encoder = CrossEncoder(
            'cross-encoder/ms-marco-MiniLM-L-6-v2',
            default_activation_function=torch.nn.Sigmoid()
        )
        
        print("RetrieverExperimentAgent initialized with Cross-Encoder and Sigmoid activation.")

    def search(self, query: str, top_k_final: int = 5, top_k_candidates: int = 25) -> Dict[str, Any]:
        """
        Performs an advanced RAG search:
        1. Get 'top_k_candidates' docs from the baseline retriever.
        2. Use the Cross-Encoder to re-score them.
        3. Return the true 'top_k_final' results.
        """
        print(f"\n--- Advanced RAG (Cross-Encoder) Search ---")
        print(f"Query: {query}")
        
        # 1. Get candidates from baseline hybrid search (fast)
        print(f"Step 1: Retrieving {top_k_candidates} candidates from baseline hybrid RAG...")
        baseline_results = self.baseline_retriever.hybrid_search(
            query, 
            alpha=0.5, # We use a 50/50 split
            top_k=top_k_candidates
        )
        
        if not baseline_results['results']:
            print("No baseline results found.")
            return {"query": query, "results": [], "diagnostics": {}}
            
        print(f"Retrieved {len(baseline_results['results'])} candidates.")

        # 2. Create (query, document) pairs for the Cross-Encoder
        sentence_pairs = [
            (query, result['text']) 
            for result in baseline_results['results']
        ]

        # 3. Re-rank with Cross-Encoder (slow but smart)
        print("Step 2: Re-ranking candidates with Cross-Encoder model...")
        # The scores will now be probabilities (0 to 1)
        scores = self.cross_encoder.predict(sentence_pairs, show_progress_bar=True)
        
        # 4. Combine results with new, smarter scores
        reranked_results = []
        for i, result in enumerate(baseline_results['results']):
            result['cross_encoder_score'] = scores[i]
            reranked_results.append(result)
            
        # 5. Sort by the new, better score
        reranked_results.sort(key=lambda x: x['cross_encoder_score'], reverse=True)
        
        print(f"Re-ranking complete. New top score: {reranked_results[0]['cross_encoder_score']:.4f}")
        
        final_results = reranked_results[:top_k_final]
        
        # Prepare diagnostics
        diagnostics = {
            "query": query,
            "top_k_final": top_k_final,
            "top_k_candidates": top_k_candidates,
            "baseline_top_5_scores": [res['score'] for res in baseline_results['results'][:5]],
            "advanced_top_5_scores": [res['cross_encoder_score'] for res in final_results]
        }
        
        # Return the *true* top-k
        return {"results": final_results, "diagnostics": diagnostics}