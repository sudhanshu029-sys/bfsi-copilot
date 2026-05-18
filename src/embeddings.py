"""
Embeddings Pipeline
Converts text chunks into vector embeddings
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
from typing import List
import json

load_dotenv()

class EmbeddingsGenerator:
    """Generate embeddings for chunks using OpenAI"""
    
    def __init__(self, model: str = "text-embedding-3-small"):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
    
    def embed_chunks(self, chunks: List[dict]) -> List[dict]:
        """
        Convert chunks to embeddings
        
        Why text-embedding-3-small?
        - Fast: processes in milliseconds
        - Cheap: ~₹0.02 per 1M tokens
        - 1536-dimensional vectors (good balance)
        - Works well for regulatory text
        """
        embedded_chunks = []
        
        for i, chunk in enumerate(chunks):
            # Skip empty chunks
            if not chunk["text"].strip():
                continue
            
            # Call OpenAI API
            response = self.client.embeddings.create(
                model=self.model,
                input=chunk["text"]
            )
            
            # Extract embedding vector
            embedding = response.data[0].embedding
            
            # Add embedding to chunk
            chunk["embedding"] = embedding
            embedded_chunks.append(chunk)
            
            # Progress indicator
            if (i + 1) % 20 == 0:
                print(f"   Embedded {i + 1}/{len(chunks)} chunks...")
        
        return embedded_chunks


if __name__ == "__main__":
    # Import ingester
    from ingestion import DocumentIngester
    
    print("="*60)
    print("Stage 2: Creating Embeddings")
    print("="*60)
    
    # Load documents
    print("\n📄 Loading documents...")
    ingester = DocumentIngester(chunk_size=500, overlap=50)
    chunks = ingester.ingest_documents("data/raw_docs")
    print(f"✅ Loaded {len(chunks)} chunks")
    
    # Create embeddings (THIS COSTS MONEY - ~₹0.05)
    print("\n🔤 Creating embeddings...")
    embedder = EmbeddingsGenerator(model="text-embedding-3-small")
    embedded_chunks = embedder.embed_chunks(chunks)
    print(f"✅ Created embeddings for {len(embedded_chunks)} chunks")
    
    # Show sample
    print(f"\n{'='*60}")
    print(f"Sample embedded chunk:")
    print(f"  Source: {embedded_chunks[0]['source']}")
    print(f"  Text length: {len(embedded_chunks[0]['text'])} chars")
    print(f"  Embedding dimension: {len(embedded_chunks[0]['embedding'])}")
    print(f"  Embedding preview: {embedded_chunks[0]['embedding'][:5]}")
    print(f"{'='*60}")