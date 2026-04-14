import json
import re
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import numpy as np
from typing import List, Dict, Any, Tuple

class VerifierAgent:
    """
    Agent for checking factuality and semantic alignment of generated text.
    """
    
    def __init__(self, sbert_model: str = 'all-MiniLM-L6-v2', nli_model: str = 'facebook/bart-large-mnli'):
        print("Initializing VerifierAgent...")
        self.sbert_model = SentenceTransformer(sbert_model)
        self.nli_classifier = pipeline("text-classification", model=nli_model)
        self.ground_truth_chunks = {}
        print("VerifierAgent initialized with SBERT and NLI models.")

    def load_ground_truth(self, path: str = "results/classical_output.json"):
        """Loads all document chunks into memory, organized by source file."""
        print(f"Loading ground truth from {path}...")
        try:
            with open(path, 'r', encoding='utf-8') as f:
                all_chunks = json.load(f)
            
            for chunk in all_chunks:
                source = chunk['metadata']['source_file']
                if source not in self.ground_truth_chunks:
                    self.ground_truth_chunks[source] = []
                self.ground_truth_chunks[source].append(chunk['cleaned_text'])
                
            print(f"Loaded {len(all_chunks)} chunks from {len(self.ground_truth_chunks)} files.")
        except Exception as e:
            print(f"Error loading ground truth: {e}")

    def parse_brief(self, brief_text: str) -> List[Dict[str, str]]:
        """
        Parses claims from the brief.
        Finds only machine-readable [src: ...] citations.
        Ignores human-readable citations like [1], [2], etc.
        """
        print("Parsing brief with new [src:...] extraction method...")
        claims = []
        
        pattern = re.compile(
            r"(.*?)\[src:\s*([\w\s().-]+\.pdf)(?:,\s*p\.\s*([\w\d\.]+))?\]", 
            re.IGNORECASE
        )

        for line in brief_text.splitlines():
            line = line.strip()
            if not line:
                continue
            
            matches = list(pattern.finditer(line))
            
            for match in matches:
                claim_text = match.group(1).strip()
                filename = match.group(2).strip()
                
                claim_text = re.sub(r"^\d+\.\s*", "", claim_text)
                
                if claim_text:
                    claims.append({
                        "claim_text": claim_text,
                        "source_file": filename
                    })
        
        print(f"Parsed {len(claims)} claims from the brief.")
        return claims

    def _find_best_chunk(self, claim_text: str, source_file: str) -> Tuple[str, float]:
        """Finds the most relevant chunk from the source file."""
        if source_file not in self.ground_truth_chunks:
            return None, 0.0
            
        chunks = self.ground_truth_chunks[source_file]
        
        claim_embedding = self.sbert_model.encode(claim_text, convert_to_tensor=True)
        chunk_embeddings = self.sbert_model.encode(chunks, convert_to_tensor=True)
        
        cos_scores = util.pytorch_cos_sim(claim_embedding, chunk_embeddings)[0]
        
        best_score_idx = np.argmax(cos_scores.cpu().numpy())
        best_score = cos_scores[best_score_idx].item()
        best_chunk = chunks[best_score_idx]
        
        return best_chunk, best_score

    def _check_nli(self, premise: str, hypothesis: str) -> str:
        """Checks if the premise entails the hypothesis."""
        try:
            input_data = {"text": premise, "text_pair": hypothesis}
            result = self.nli_classifier(input_data, truncation=True)
            return result['label'].lower()

        except Exception as e:
            print(f"  [NLI Error]: {e}")
            return "nli_error"

    def verify(self, brief_text: str) -> Dict[str, Any]:
        """
        Runs the full verification pipeline on a policy brief.
        This function *always* returns a dictionary.
        """
        if not self.ground_truth_chunks:
            self.load_ground_truth()
            
        claims = self.parse_brief(brief_text)
        if not claims:
            return {"error": "No claims parsed. Check brief format."}
            
        verification_results = []
        overall_metrics = {
            "total_claims": len(claims),
            "semantically_aligned": 0,
            "factually_entailed": 0,
        }
        
        print(f"Verifying {len(claims)} claims...")
        for i, claim in enumerate(claims):
            print(f"  Checking claim {i+1}/{len(claims)}...")
            
            best_chunk, alignment_score = self._find_best_chunk(
                claim['claim_text'], 
                claim['source_file']
            )
            
            if best_chunk is None:
                nli_label = "source_not_found"
            else:
                nli_label = self._check_nli(best_chunk, claim['claim_text'])

            result = {
                "claim": claim['claim_text'],
                "source": claim['source_file'],
                "semantic_alignment": alignment_score,
                "factuality": nli_label,
                "is_aligned": alignment_score >= 0.8,
                "is_entailed": nli_label == "entailment",
                "supporting_chunk": best_chunk
            }
            verification_results.append(result)
            
            if result['is_aligned']:
                overall_metrics['semantically_aligned'] += 1
            if result['is_entailed']:
                overall_metrics['factually_entailed'] += 1
                
        if overall_metrics['total_claims'] > 0:
            overall_metrics['alignment_rate'] = (
                overall_metrics['semantically_aligned'] / overall_metrics['total_claims']
            )
            overall_metrics['entailment_rate'] = (
                overall_metrics['factually_entailed'] / overall_metrics['total_claims']
            )
        else:
            overall_metrics['alignment_rate'] = 0.0
            overall_metrics['entailment_rate'] = 0.0
        
        return {
            "overall_metrics": overall_metrics,
            "claim_by_claim": verification_results
        }
