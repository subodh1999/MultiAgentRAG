import json
import os
from src.agents.pdf_ingestion_agent import PDFIngestionAgent
from src.agents.preprocessor_agent import PreprocessorAgent

# Define constants
PDF_DIR = "Data"
OUTPUT_DIR = "results"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "classical_output.json")

def main():
    print("--- Starting Task 1: PDF Ingestion & Pre-Processing ---")
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Initialize Agents
    ingestion_agent = PDFIngestionAgent(chunk_size=1000, chunk_overlap=150)
    preprocessor_agent = PreprocessorAgent(spacy_model="en_core_web_sm")
    
    # 2. Run PDF Ingestion
    print(f"\n[Phase 1: Ingestion]")
    document_chunks = ingestion_agent.parse_pdfs_from_directory(PDF_DIR)
    
    if not document_chunks:
        print("No documents found or parsed. Please check the 'data/pdfs' directory.")
        return
        
    # 3. Run Pre-processing
    print(f"\n[Phase 2: Pre-processing]")
    processed_output = preprocessor_agent.process_documents(document_chunks)
    
    # 4. Save Output
    print(f"\n[Phase 3: Saving Output]")
    try:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(processed_output, f, indent=4)
        print(f"Successfully saved classical NLP output to {OUTPUT_FILE}")
    except Exception as e:
        print(f"Error saving output to JSON: {e}")
        
    print("\n--- Task 1 Complete ---")

if __name__ == "__main__":
    main()