import spacy
from typing import List, Dict, Any

class PreprocessorAgent:
    """
    Agent responsible for classical NLP pre-processing using spaCy.
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initializes the agent and loads the spaCy model.
        """
        try:
            self.nlp = spacy.load(spacy_model)
            print(f"PreprocessorAgent initialized with spaCy model '{spacy_model}'.")
        except IOError:
            print(f"Error: spaCy model '{spacy_model}' not found.")
            print(f"Please run: python -m spacy download {spacy_model}")
            raise

    def process_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Processes a list of document chunks, adding NLP annotations.
        """
        print(f"Processing {len(documents)} document chunks...")
        processed_data = []
        
        for i, doc in enumerate(documents):
            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(documents)} chunks...")
                
            original_text = doc['text']
            
            # 1. Lowercase the text
            text = original_text.lower()
            
            # 2. Normalize whitespace (removes newlines, tabs, and extra spaces)
            text = " ".join(text.split())
            
            # Now, process the cleaned text with spaCy
            spacy_doc = self.nlp(text)
            
            # Extract NLP features
            tokens = [{'text': token.text, 'lemma': token.lemma_, 'pos': token.pos_} for token in spacy_doc]
            entities = [{'text': ent.text, 'label': ent.label_} for ent in spacy_doc.ents]
            
            # Add to our output structure
            processed_data.append({
                'id': f"chunk_{i}",
                'original_text': original_text, # Store the text as it came from the PDF
                'cleaned_text': text,         # Store the cleaned text
                'metadata': doc['metadata'],
                'nlp_analysis': {
                    'tokens': tokens,   # These tokens are from the *cleaned* text
                    'entities': entities # These entities are from the *cleaned* text
                }
            })
            
        print("Processing complete.")
        return processed_data