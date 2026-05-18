"""
Document Ingestion Pipeline
Loads regulatory PDFs, chunks them smartly, stores metadata
"""

import os
import fitz  # PyMuPDF
import tiktoken
from typing import List, Dict

class DocumentIngester:
    """Loads PDFs and creates chunks with metadata"""
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.stride = chunk_size - overlap
        self.encoder = tiktoken.encoding_for_model("gpt-3.5-turbo")
        self.chunks = []
    
    def load_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF"""
        doc = fitz.open(pdf_path)
        text = ""
        for page_num, page in enumerate(doc):
            text += f"\n[PAGE {page_num + 1}]\n"
            text += page.get_text()
        return text
    
    def chunk_text(self, text: str, source_doc: str) -> List[Dict]:
        """Split text into chunks with metadata"""
        tokens = self.encoder.encode(text)
        chunks = []
        
        for i in range(0, len(tokens), self.stride):
            chunk_tokens = tokens[i:i + self.chunk_size]
            chunk_text = self.encoder.decode(chunk_tokens)
            
            chunk = {
                "text": chunk_text,
                "source": source_doc,
                "tokens": len(chunk_tokens),
                "chunk_id": len(chunks)
            }
            chunks.append(chunk)
        
        return chunks
    
    def ingest_documents(self, pdf_folder: str) -> List[Dict]:
        """Load all PDFs from a folder"""
        all_chunks = []
        
        for filename in os.listdir(pdf_folder):
            if filename.endswith(".pdf"):
                pdf_path = os.path.join(pdf_folder, filename)
                print(f"📄 Loading: {filename}")
                
                # Load and chunk
                text = self.load_pdf(pdf_path)
                chunks = self.chunk_text(text, source_doc=filename)
                all_chunks.extend(chunks)
                
                print(f"   ✅ Created {len(chunks)} chunks")
        
        self.chunks = all_chunks
        return all_chunks


if __name__ == "__main__":
    # Test the ingester
    ingester = DocumentIngester(chunk_size=500, overlap=50)
    chunks = ingester.ingest_documents("data/raw_docs")
    
    print(f"\n{'='*60}")
    print(f"✅ Total chunks created: {len(chunks)}")
    if chunks:
        print(f"\nSample chunk:")
        print(f"  Source: {chunks[0]['source']}")
        print(f"  Tokens: {chunks[0]['tokens']}")
        print(f"  Text preview: {chunks[0]['text'][:200]}...")
    print(f"{'='*60}")