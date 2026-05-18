"""
MAIN PIPELINE ORCHESTRATOR
Runs the complete RAG system end-to-end WITHOUT redundant computation
"""

import os
import pickle
from datetime import datetime
from dotenv import load_dotenv
from typing import Dict

from ingestion import DocumentIngester
from embeddings import EmbeddingsGenerator
from retrieval import HybridRetriever
from generation import AnswerGenerator

load_dotenv()


class RAGPipeline:
    """Complete RAG system in one place"""
    
    def __init__(self, use_saved_state: bool = True):
        self.use_saved_state = use_saved_state
        self.retriever = None
        self.generator = None
        self.state_file = "data/pipeline_state.pkl"
        
    def setup(self):
        """INITIAL SETUP: Compute everything once"""
        
        print("="*70)
        print("RAG PIPELINE SETUP (One-time)")
        print("="*70)
        
        # Step 1: Load documents
        print("\n📄 Step 1: Loading documents...")
        ingester = DocumentIngester(chunk_size=500, overlap=50)
        chunks = ingester.ingest_documents("data/raw_docs")
        print(f"✅ Loaded {len(chunks)} chunks from PDFs")
        
        # Step 2: Create embeddings
        print("\n🔤 Step 2: Creating embeddings...")
        print("   ⚠️  This costs ₹0.05 (one-time cost)")
        embedder = EmbeddingsGenerator()
        embedded_chunks = embedder.embed_chunks(chunks)
        print(f"✅ Created {len(embedded_chunks)} embeddings")
        
        # Step 3: Setup retriever
        print("\n🔍 Step 3: Setting up retriever...")
        self.retriever = HybridRetriever()
        self.retriever.store_embeddings_in_chromadb(embedded_chunks)
        self.retriever.setup_bm25(embedded_chunks)
        print("✅ Retriever ready")
        
        # Step 4: Setup generator
        print("\n💬 Step 4: Setting up generator...")
        self.generator = AnswerGenerator()
        print("✅ Generator ready")
        
        # Step 5: Save state
        print("\n💾 Step 5: Saving state to disk...")
        self._save_state(embedded_chunks)
        print(f"✅ Saved to {self.state_file}")
        
        print("\n" + "="*70)
        print("SETUP COMPLETE")
        print("="*70)
        
    def load_state(self):
        """Load saved state from disk"""
        
        if not os.path.exists(self.state_file):
            print("❌ State file not found. Run setup() first.")
            return False
        
        print(f"📂 Loading saved state from {self.state_file}...")
        
        with open(self.state_file, 'rb') as f:
            state = pickle.load(f)
        
        embedded_chunks = state['embedded_chunks']
        
        # Recreate retriever from embedded chunks
        self.retriever = HybridRetriever()
        self.retriever.store_embeddings_in_chromadb(embedded_chunks)
        self.retriever.setup_bm25(embedded_chunks)
        self.generator = AnswerGenerator()
        
        print("✅ State loaded successfully")
        return True
    
    def _save_state(self, embedded_chunks):
        """Save pipeline state to disk"""
        os.makedirs("data", exist_ok=True)
        
        state = {
            'embedded_chunks': embedded_chunks,
            'timestamp': datetime.now().isoformat(),
            'num_chunks': len(embedded_chunks)
        }
        
        with open(self.state_file, 'wb') as f:
            pickle.dump(state, f)
    
    def query(self, question: str, top_k: int = 3) -> Dict:
        """Run a query"""
        
        if self.retriever is None or self.generator is None:
            print("❌ Pipeline not initialized. Call setup() or load_state() first.")
            return None
        
        print(f"\n{'='*70}")
        print(f"QUERY: {question}")
        print(f"{'='*70}")
        
        # Retrieve
        retrieved = self.retriever.retrieve_hybrid(question, top_k=top_k)
        
        # Generate
        result = self.generator.generate_answer(question, retrieved)
        
        return result
    
    def display_result(self, result: Dict):
        """Pretty-print the result"""
        
        if result is None:
            return
        
        print("\n" + "="*70)
        print("ANSWER")
        print("="*70)
        print(f"\n{result['answer']}")
        
        print("\n" + "-"*70)
        print("METADATA")
        print("-"*70)
        print(f"\n✅ Confidence: {result['confidence_score']:.0%}")
        print(f"📄 Sources: {', '.join(result['sources_cited'])}")
        print(f"💰 Cost: ₹{result['cost_inr']:.2f}")
        print(f"⏱️  Time: {result['total_time_seconds']:.1f}s")


if __name__ == "__main__":
    
    # First run: Setup
    pipeline = RAGPipeline(use_saved_state=False)
    pipeline.setup()
    
    # Run queries
    print("\n\n" + "="*70)
    print("RUNNING QUERIES (No embeddings recomputed)")
    print("="*70)
    
    test_queries = [
        "What does RBI say about AI explainability?",
        "Section 4.2 governance requirements",
    ]
    
    for test_query in test_queries:
        result = pipeline.query(test_query, top_k=3)
        pipeline.display_result(result)
        print("\n")