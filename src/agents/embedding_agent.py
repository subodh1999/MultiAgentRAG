from gensim.models import Word2Vec
from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

class EmbeddingAgent:
    """
    Agent for creating and comparing word and sentence embeddings.
    """
    
    def __init__(self, sbert_model_name: str = 'all-MiniLM-L6-v2'):
        # For SBERT (Sentence-BERT)
        self.sbert_model = SentenceTransformer(sbert_model_name)
        print(f"EmbeddingAgent initialized with SBERT model '{sbert_model_name}'.")

    def train_word2vec(self, lemma_lists: List[List[str]]) -> Word2Vec:
        """
        Trains a Word2Vec model on the provided lemmatized token lists.
        """
        print(f"\nTraining Word2Vec model on {len(lemma_lists)} documents...")
        # min_count=2: ignore words that appear less than twice
        # vector_size=100: 100-dimensional vectors
        w2v_model = Word2Vec(sentences=lemma_lists, vector_size=100, window=5, min_count=2, workers=4)
        print("Word2Vec training complete.")
        
        # You can optionally test the model
        try:
            test_word = w2v_model.wv.index_to_key[0]
            sims = w2v_model.wv.most_similar(test_word, topn=5)
            print(f"Word2Vec test: 5 words most similar to '{test_word}': {[s[0] for s in sims]}")
        except Exception as e:
            print(f"Word2Vec test failed (corpus might be too small): {e}")
            
        return w2v_model

    def get_sbert_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generates SBERT embeddings for a list of document chunks.
        """
        print(f"\nGenerating SBERT embeddings for {len(texts)} documents...")
        embeddings = self.sbert_model.encode(texts, show_progress_bar=True)
        print(f"SBERT embeddings generated with shape: {embeddings.shape}")
        return embeddings