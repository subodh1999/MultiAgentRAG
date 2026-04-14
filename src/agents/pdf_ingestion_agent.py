import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any
import os

class PDFIngestionAgent:
    """
    Agent responsible for parsing PDFs and chunking the text.
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initializes the agent with a text splitter.
        """
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len
        )
        print(f"PDFIngestionAgent initialized with chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

    def parse_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Parses a single PDF, extracts text, and splits it into chunks.
        
        Each chunk is returned as a dictionary with its content and metadata.
        """
        print(f"Parsing {file_path}...")
        documents = []
        try:
            with pdfplumber.open(file_path) as pdf:
                full_text = ""
                for i, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        # Create chunks for each page's text
                        page_chunks = self.text_splitter.create_documents([page_text])
                        
                        # Add metadata to each chunk
                        for chunk in page_chunks:
                            documents.append({
                                'text': chunk.page_content,
                                'metadata': {
                                    'source_file': os.path.basename(file_path),
                                    'page_number': i + 1
                                }
                            })
            print(f"Successfully parsed {len(documents)} chunks from {file_path}.")
            return documents
        
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return []

    def parse_pdfs_from_directory(self, directory_path: str) -> List[Dict[str, Any]]:
        """
        Parses all PDF files in a given directory.
        """
        all_documents = []
        for filename in os.listdir(directory_path):
            if filename.lower().endswith('.pdf'):
                file_path = os.path.join(directory_path, filename)
                all_documents.extend(self.parse_pdf(file_path))
        
        print(f"\nTotal documents chunked from all PDFs: {len(all_documents)}")
        return all_documents