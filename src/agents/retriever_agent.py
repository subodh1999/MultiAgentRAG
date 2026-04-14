import os
import json
import pickle
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any

# Load environment variables
load_dotenv()

class RetrieverAgent:
    """
    Agent for Hybrid RAG:
    - Sparse retrieval using BM25
    - Dense retrieval using Pinecone (SBERT)
    """
    
    def __init__(self, sbert_model_name: str = 'all-MiniLM-L6-v2'):
        # --- Common ---
        self.texts: List[str] = []
        self.doc_metadata: List[Dict[str, Any]] = []
        self.sbert_model = SentenceTransformer(sbert_model_name)
        
        # --- Sparse (BM25) ---
        self.bm25_index_path = "results/bm25_index.pkl"
        self.bm25: BM25Okapi = None

        # --- Dense (Pinecone) ---
        self.pinecone_index_name = "rag-policy-index"
        self.pinecone_dim = 384 # Dimension of 'all-MiniLM-L6-v2'
        
        try:
            api_key = os.getenv("PINECONE_API_KEY")
            if not api_key:
                raise ValueError("PINECONE_API_KEY not found in .env file.")
            
            self.pc = Pinecone(api_key=api_key)
            self.pinecone_index = self._initialize_pinecone_index()
            print("RetrieverAgent initialized: SBERT loaded, Pinecone connected.")
            
        except Exception as e:
            print(f"Error initializing Pinecone: {e}")
            print("Please ensure your PINECONE_API_KEY is correct in the .env file.")
            self.pc = None
            self.pinecone_index = None

    def _initialize_pinecone_index(self):
        """Checks if Pinecone index exists. If not, creates it."""
        if self.pinecone_index_name not in self.pc.list_indexes().names():
            print(f"Index '{self.pinecone_index_name}' not found. Creating...")
            self.pc.create_index(
                name=self.pinecone_index_name,
                dimension=self.pinecone_dim,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
            print("Index created. Please wait a moment for it to initialize...")
            import time
            time.sleep(60) # Give Pinecone time to set up
        
        return self.pc.Index(self.pinecone_index_name)

    def load_documents(self, data_path: str = "results/classical_output.json"):
        """Loads the processed chunks from Task 1."""
        print(f"Loading processed documents from {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            processed_data = json.load(f)
        
        self.texts = [doc['cleaned_text'] for doc in processed_data]
        self.doc_metadata = [
            {
                "id": doc['id'],
                "text": doc['cleaned_text'], # Store full text in metadata
                "source": doc['metadata']['source_file'],
                "page": doc['metadata']['page_number']
            } 
            for doc in processed_data
        ]
        print(f"Loaded {len(self.texts)} document chunks.")

    def build_sparse_index(self):
        """Builds and saves the BM25 index."""
        if not self.texts:
            self.load_documents()
            
        print("Building BM25 sparse index...")
        tokenized_corpus = [doc.split(" ") for doc in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # Save the index to disk
        with open(self.bm25_index_path, 'wb') as f:
            pickle.dump(self.bm25, f)
        print(f"BM25 index built and saved to {self.bm25_index_path}")

    def build_dense_index(self, batch_size: int = 100):
        """Generates SBERT embeddings and upserts them to Pinecone."""
        if self.pinecone_index is None:
            print("Pinecone index not initialized. Aborting build.")
            return

        if not self.texts:
            self.load_documents()
            
        print(f"Generating SBERT embeddings for {len(self.texts)} chunks...")
        embeddings = self.sbert_model.encode(self.texts, show_progress_bar=True)
        
        print("Upserting embeddings to Pinecone...")
        for i in range(0, len(self.texts), batch_size):
            batch_end = min(i + batch_size, len(self.texts))
            batch = embeddings[i:batch_end]
            
            # Create vectors for upsert
            vectors_to_upsert = []
            for j, embedding in enumerate(batch):
                doc_index = i + j
                vectors_to_upsert.append({
                    "id": self.doc_metadata[doc_index]['id'],
                    "values": embedding.tolist(),
                    "metadata": self.doc_metadata[doc_index]
                })
            
            # Upsert batch
            if vectors_to_upsert:
                self.pinecone_index.upsert(vectors=vectors_to_upsert)
                
        print(f"Dense index built. {len(self.texts)} vectors upserted to Pinecone.")

    def load_sparse_index(self):
        """Loads a pre-built BM25 index from disk."""
        if os.path.exists(self.bm25_index_path):
            with open(self.bm25_index_path, 'rb') as f:
                self.bm25 = pickle.load(f)
            print(f"Loaded BM25 index from {self.bm25_index_path}")
            if not self.texts:
                self.load_documents()
        else:
            raise FileNotFoundError("BM25 index file not found. Please run indexing.")

    def _normalize_scores(self, scores: Dict[str, float]) -> Dict[str, float]:
        """Min-max normalization to scale scores to [0, 1]."""
        min_score = min(scores.values())
        max_score = max(scores.values())
        
        if max_score == min_score:
            # All scores are the same, return 1.0 or 0.0
            return {doc_id: 1.0 for doc_id in scores}

        return {
            doc_id: (score - min_score) / (max_score - min_score)
            for doc_id, score in scores.items()
        }

    def hybrid_search(self, query: str, alpha: float = 0.5, top_k: int = 10) -> Dict[str, Any]:
        """
        Performs hybrid search using the formula:
        S_final = alpha * S_dense + (1 - alpha) * S_sparse
        """
        if self.bm25 is None or self.pinecone_index is None:
            raise Exception("Indexes not loaded. Run indexing or load_sparse_index().")
        
        print(f"\nPerforming hybrid search for: '{query}' with alpha={alpha}")
        
        # --- 1. Sparse Search (BM25) ---
        tokenized_query = query.lower().split(" ")
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Get top_k * 2 to ensure we have enough results for fusion
        top_n_sparse = np.argsort(bm25_scores)[::-1][:top_k * 2] 
        sparse_scores = {
            self.doc_metadata[i]['id']: bm25_scores[i] 
            for i in top_n_sparse if bm25_scores[i] > 0
        }

        # --- 2. Dense Search (Pinecone) ---
        query_embedding = self.sbert_model.encode(query).tolist()
        dense_results = self.pinecone_index.query(
            vector=query_embedding,
            top_k=top_k * 2,
            include_metadata=True
        )
        dense_scores = {
            match['id']: match['score'] 
            for match in dense_results['matches']
        }
        
        # --- 3. Score Normalization & Fusion ---
        if not sparse_scores and not dense_scores:
            print("No results found.")
            return {"query": query, "results": [], "diagnostics": {}}

        # Normalize scores
        norm_sparse_scores = self._normalize_scores(sparse_scores) if sparse_scores else {}
        norm_dense_scores = self._normalize_scores(dense_scores) if dense_scores else {}

        # Get all unique doc IDs from both searches
        all_doc_ids = set(norm_sparse_scores.keys()).union(set(norm_dense_scores.keys()))
        
        # Combine scores
        combined_scores = {}
        for doc_id in all_doc_ids:
            sparse = norm_sparse_scores.get(doc_id, 0)
            dense = norm_dense_scores.get(doc_id, 0)
            combined_scores[doc_id] = (alpha * dense) + ((1 - alpha) * sparse)

        # --- 4. Rank and Return ---
        sorted_results = sorted(combined_scores.items(), key=lambda item: item[1], reverse=True)
        
        # Get full metadata for the final top_k results
        final_results = []
        for doc_id, score in sorted_results[:top_k]:
            # Get metadata from dense results if available (faster)
            match = next((m['metadata'] for m in dense_results['matches'] if m['id'] == doc_id), None)
            if not match:
                # If not in dense results, find it in our loaded metadata
                match = next((m for m in self.doc_metadata if m['id'] == doc_id), None)
            
            final_results.append({
                "id": doc_id,
                "score": score,
                "text": match['text'],
                "source": match['source'],
                "page": match['page']
            })

        print(f"Found {len(final_results)} results.")
        
        # Save diagnostics
        diagnostics = {
            "query": query,
            "alpha": alpha,
            "sparse_results_count": len(sparse_scores),
            "dense_results_count": len(dense_scores),
            "combined_results_count": len(final_results),
            "sparse_scores_raw": sparse_scores,
            "dense_scores_raw": dense_scores,
            "sparse_scores_norm": norm_sparse_scores,
            "dense_scores_norm": norm_dense_scores,
            "combined_scores": dict(sorted_results[:top_k])
        }
        
        return {"results": final_results, "diagnostics": diagnostics}


import numpy as np