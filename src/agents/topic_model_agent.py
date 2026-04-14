import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from typing import List, Dict, Any
import numpy as np

class TopicModelAgent:
    """
    Agent for discovering topics in the document corpus using NMF.
    """
    
    def __init__(self, n_topics: int = 10, spacy_model: str = "en_core_web_sm"):
        self.n_topics = n_topics
        self.nlp = spacy.load(spacy_model, disable=['parser', 'ner'])
        self.vectorizer = TfidfVectorizer(max_df=0.95, min_df=2)
        self.nmf_model = NMF(n_components=self.n_topics, random_state=42)
        print(f"TopicModelAgent initialized for {n_topics} topics.")

    def _preprocess_for_topic_modeling(self, texts: List[str]) -> List[str]:
        """
        Internal method to preprocess text for topic modeling:
        - Lemmatizes
        - Removes stopwords
        - Removes punctuation
        """
        print("Preprocessing text for topic modeling...")
        processed_texts = []
        for doc in self.nlp.pipe(texts, batch_size=50):
            lemmas = [
                token.lemma_ for token in doc 
                if not token.is_stop and not token.is_punct and token.is_alpha
            ]
            processed_texts.append(" ".join(lemmas))
        print("Preprocessing complete.")
        return processed_texts

    def get_topics(self, documents: List[str]) -> Dict[str, Any]:
        """
        Runs the full topic modeling pipeline.
        
        Returns:
            A dictionary containing:
            - 'topic_labels': A numpy array assigning a topic index to each document.
            - 'top_words': A dictionary of top words for each topic.
        """
        # 1. Preprocess text
        processed_texts = self._preprocess_for_topic_modeling(documents)
        
        # 2. Vectorize
        print("Vectorizing text (TF-IDF)...")
        tfidf_matrix = self.vectorizer.fit_transform(processed_texts)
        
        # 3. Run NMF and get topic distributions
        print("Running NMF to discover topics...")
        self.nmf_model.fit(tfidf_matrix)
        topic_distribution = self.nmf_model.transform(tfidf_matrix)
        
        # 4. Assign each document to the topic with the highest score
        topic_labels = np.argmax(topic_distribution, axis=1)
        
        # 5. Get top words for display
        print(f"\n--- Top {self.n_topics} Topics Discovered ---")
        feature_names = self.vectorizer.get_feature_names_out()
        topic_word_map = {}
        for topic_idx, topic in enumerate(self.nmf_model.components_):
            top_words = [feature_names[i] for i in topic.argsort()[:-10 - 1:-1]]
            topic_word_map[topic_idx] = " | ".join(top_words)
            print(f"Topic #{topic_idx + 1}: {topic_word_map[topic_idx]}")
        print("-------------------------------------------\n")

        return {
            'labels': topic_labels,
            'words': topic_word_map
        }