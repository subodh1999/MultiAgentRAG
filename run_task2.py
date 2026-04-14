import json
import os
from src.agents.topic_model_agent import TopicModelAgent
from src.agents.embedding_agent import EmbeddingAgent
from src.agents.visualizer_agent import VisualizerAgent

# Define constants
INPUT_FILE = "results/classical_output.json"
PLOT_OUTPUT = "results/plots/embedding_map.png"

def load_data(file_path: str) -> list:
    """Loads the processed data from Task 1."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not data:
            print("Input file is empty.")
            return []
        print(f"Successfully loaded {len(data)} processed chunks from {file_path}")
        return data
    except FileNotFoundError:
        print(f"Error: Input file not found at {file_path}")
        print("Please make sure you have run Task 1 successfully.")
        return []
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {file_path}")
        return []

def main():
    print("--- Starting Task 2: Topic Modeling & Representation Diagnostics ---")
    
    # 1. Load data
    processed_chunks = load_data(INPUT_FILE)
    if not processed_chunks:
        return
        
    # Extract the data we need
    list_of_cleaned_texts = [doc['cleaned_text'] for doc in processed_chunks]
    lemma_lists = [
        [token['lemma'] for token in doc['nlp_analysis']['tokens']] 
        for doc in processed_chunks
    ]
    
    # 2. Run Topic Modeling
    topic_agent = TopicModelAgent(n_topics=10)
   
    topic_results = topic_agent.get_topics(list_of_cleaned_texts)
    topic_labels = topic_results['labels']
    
    # 3. Run Embedding Generation
    embedding_agent = EmbeddingAgent()
    w2v_model = embedding_agent.train_word2vec(lemma_lists)
    sbert_embeddings = embedding_agent.get_sbert_embeddings(list_of_cleaned_texts)
    
    # 4. Run Visualization
    visualizer_agent = VisualizerAgent()

    # Pass the topic_labels to the plotting function
    visualizer_agent.plot_embedding_map(sbert_embeddings, topic_labels, PLOT_OUTPUT)
    
    print("\n--- Task 2 Complete ---")

if __name__ == "__main__":
    main()