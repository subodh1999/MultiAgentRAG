import matplotlib.pyplot as plt
import seaborn as sns
import umap
import numpy as np
import pandas as pd
import os
import networkx as nx  # Make sure 'networkx' is in requirements.txt
from typing import List, Dict, Any

class VisualizerAgent:
    """
    Agent for visualizing high-dimensional data, like embeddings,
    and pipeline performance.
    """
    
    def __init__(self):
        print("VisualizerAgent initialized.")
        
    def plot_embedding_map(self, embeddings: np.ndarray, 
                           topic_labels: np.ndarray, 
                           output_file: str):
        """
        Plots a 2D UMAP representation of the given embeddings,
        colored by topic, with topic centroids.
        Saves it to a file.
        """
        print(f"\nGenerating 2D embedding map for {embeddings.shape[0]} vectors...")
        
        try:
            # 1. Reduce dimensions using UMAP
            reducer = umap.UMAP(n_neighbors=15, n_components=2, min_dist=0.1, metric='cosine', random_state=42)
            umap_result = reducer.fit_transform(embeddings)
            print("UMAP reduction complete.")
            
            # 2. Create a DataFrame for easier plotting
            df = pd.DataFrame(umap_result, columns=['x', 'y'])
            df['topic'] = topic_labels
            
            # 3. Calculate centroids (the "center dots")
            centroids = df.groupby('topic')[['x', 'y']].mean()
            print("Calculated topic centroids.")
            
            # 4. Plot the result
            plt.figure(figsize=(14, 12))
            
            scatter = sns.scatterplot(
                data=df,
                x='x', 
                y='y', 
                hue='topic',
                palette='Spectral',
                s=20, 
                alpha=0.5,
                legend='full'
            )
            
            sns.scatterplot(
                data=centroids,
                x='x',
                y='y',
                color='black',
                s=250,
                marker='o',
                edgecolor='white',
                linewidth=1,
                zorder=5,
                label='Topic Center'
            )
            
            plt.title('2D UMAP Projection of Document Chunks (Colored by Topic)', fontsize=18)
            plt.xlabel('UMAP Component 1', fontsize=12)
            plt.ylabel('UMAP Component 2', fontsize=12)
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
            
            # 5. Save the plot
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            plt.savefig(output_file, bbox_inches='tight')
            print(f"Successfully saved embedding map to {output_file}")
            plt.close()
        except Exception as e:
            print(f"Error in plot_embedding_map: {e}")

    # --- THIS IS THE MISSING FUNCTION ---
    def plot_confidence_trajectory(self, run_log: List[Dict[str, Any]], output_dir: str):
        """
        Plots the confidence (entailment rate) and alignment rate over runs.
        """
        if not run_log:
            print("VisualizerAgent: No run log data to plot.")
            return

        print("VisualizerAgent: Plotting confidence trajectories...")
        
        try:
            # Extract data for plotting
            timestamps = [entry['timestamp'] for entry in run_log]
            confidence = [entry['performance']['confidence'] for entry in run_log]
            alignment = [entry['performance']['alignment_rate'] for entry in run_log]
            run_numbers = list(range(1, len(timestamps) + 1))

            plt.figure(figsize=(12, 7))
            
            plt.plot(run_numbers, confidence, marker='o', linestyle='-', label='Factual Confidence (Entailment Rate)', color='blue')
            plt.plot(run_numbers, alignment, marker='s', linestyle='--', label='Semantic Alignment Rate (>= 0.8)', color='green')

            plt.title('Pipeline Performance Over Time', fontsize=16)
            plt.xlabel('Run Number', fontsize=12)
            plt.ylabel('Rate (0.0 to 1.0)', fontsize=12)
            plt.xticks(run_numbers)
            plt.ylim(0, 1.05) # Set y-axis from 0 to 1
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.6)
            
            # Save the plot
            output_file = os.path.join(output_dir, "confidence_trajectory.png")
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(output_file)
            print(f"Successfully saved confidence plot to {output_file}")
            plt.close()
        except Exception as e:
            print(f"Error in plot_confidence_trajectory: {e}")
            
    # --- THIS IS THE AGENT GRAPH PLOT ---
    def plot_agent_graph(self, output_dir: str):
        """
        Draws and saves a diagram of the agent pipeline graph.
        """
        print("VisualizerAgent: Plotting agent graph...")
        
        try:
            G = nx.DiGraph() # A directed graph

            # Define all nodes in the pipeline
            nodes = [
                "START", "guardrails", "plan", "retrieve", 
                "summarize", "pro_debate", "con_debate", 
                "consensus", "verify", "END"
            ]
            G.add_nodes_from(nodes)

            # Define all edges (connections)
            edges = [
                ("START", "guardrails"),
                ("guardrails", "plan", "safe"),
                ("guardrails", "END", "injection"),
                ("plan", "retrieve"),
                ("retrieve", "summarize", "docs found"),
                ("retrieve", "END", "no docs"),
                ("summarize", "pro_debate"),
                ("pro_debate", "con_debate"),
                ("con_debate", "consensus"),
                ("consensus", "verify"),
                ("verify", "END")
            ]
            
            # Add edges with labels
            for edge in edges:
                if len(edge) == 3:
                    G.add_edge(edge[0], edge[1], label=edge[2])
                else:
                    G.add_edge(edge[0], edge[1])

            # Draw the graph
            plt.figure(figsize=(16, 10))
            pos = nx.spring_layout(G, k=0.9, seed=42) # 'k' adjusts spacing
            
            nx.draw_networkx_nodes(G, pos, node_size=3000, node_color='lightblue', alpha=0.9)
            nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
            nx.draw_networkx_edges(G, pos, edgelist=G.edges(), arrowstyle='->', arrowsize=20)
            edge_labels = nx.get_edge_attributes(G, 'label')
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red')

            plt.title("Agent Pipeline Graph", fontsize=20)
            plt.axis('off') # Hide the axes
            
            # Save the plot
            output_file = os.path.join(output_dir, "agent_graph.png")
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(output_file)
            print(f"Successfully saved agent graph to {output_file}")
            plt.close()
        except Exception as e:
            print(f"Error in plot_agent_graph: {e}")
    
    # ... (keep all the other plot functions) ...

    def plot_retrieval_comparison(self, comparison_data: Dict[str, Any], output_file: str):
        """
        Plots a bar chart comparing the scores of baseline vs. advanced retrieval.
        """
        print("VisualizerAgent: Plotting retrieval score comparison...")
        try:
            baseline_scores = comparison_data.get('baseline_top_5_scores', [])
            advanced_scores = comparison_data.get('advanced_top_5_scores', [])
            
            if not baseline_scores or not advanced_scores:
                print("  [Plot Error] No scores to plot.")
                return

            n = len(baseline_scores)
            index = np.arange(n)
            bar_width = 0.35

            plt.figure(figsize=(14, 7))
            
            plt.bar(index, baseline_scores, bar_width, label='Baseline (Task 3)', color='orange')
            plt.bar(index + bar_width, advanced_scores, bar_width, label='Advanced (Task 8)', color='blue')
            
            plt.xlabel('Document Rank', fontsize=12)
            plt.ylabel('Relevance Score', fontsize=12)
            plt.title('Baseline (Hybrid) vs. Advanced (Cross-Encoder) Retrieval Scores', fontsize=16)
            plt.xticks(index + bar_width / 2, [f'Rank {i+1}' for i in range(n)])
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.6)
            
            # Save the plot
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            plt.savefig(output_file, bbox_inches='tight')
            print(f"Successfully saved retrieval comparison plot to {output_file}")
            plt.close()
            
        except Exception as e:
            print(f"Error in plot_retrieval_comparison: {e}")