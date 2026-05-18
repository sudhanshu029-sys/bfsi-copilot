"""
GENERATION PIPELINE
Claude generates answers from retrieved chunks with hallucination checking

ARCHITECTURE:
1. Format retrieved chunks into context
2. Build system prompt (constrains Claude to use only provided context)
3. Send to Claude Sonnet for generation
4. LLM-as-Judge: Second call validates answer against source chunks
5. Log cost and observability
6. Return answer with confidence score

WHY TWO LLM CALLS?
=================
Hallucination = LLM making up facts not in source material

Example (BAD):
  Retrieved chunks: "RBI requires explainability"
  Claude generates: "RBI requires explainability and daily reporting"
  Problem: "daily reporting" NOT in chunks (hallucinated)
  
Solution: Second LLM validates every claim

Example (GOOD):
  Retrieved chunks: "RBI requires explainability"
  Claude generates: "RBI requires explainability and daily reporting"
  Validator LLM: "Claim 1 ✓ (supported), Claim 2 ✗ (not in source)"
  System: Returns answer with confidence=0.5 or asks for regeneration
"""

import os
import time
import json
from datetime import datetime
from typing import List, Dict, Tuple
from dotenv import load_dotenv

from anthropic import Anthropic
from langsmith import traceable
from langsmith.wrappers import wrap_openai

load_dotenv()

# Wrap Anthropic client for LangSmith tracing
anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


class CostTracker:
    """Same cost tracker as retrieval.py"""
    
    def __init__(self, log_file: str = "data/cost_log.jsonl"):
        self.log_file = log_file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    def log_operation(self, operation: str, tokens_input: int, tokens_output: int,
                     model: str, cost_usd: float):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            "tokens_input": tokens_input,
            "tokens_output": tokens_output,
            "model": model,
            "cost_usd": cost_usd,
            "cost_inr": cost_usd * 83
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(entry) + '\n')


class AnswerGenerator:
    """
    Generates answers from retrieved chunks using Claude
    
    DESIGN PATTERN: RAG + Validation
    
    Step 1: Format context from retrieved chunks
    ==========================================
    Why format?
    - Chunks are raw text, might have page breaks, formatting noise
    - Format adds structure: [SOURCE] [CONTENT] [CHUNK_ID]
    - Claude understands structured context better
    - Easier to trace which chunk contributed to which part of answer
    
    Example raw chunk:
    [PAGE 42]
4.2.3 Governance Requirements
The institution must maintain...
Example formatted chunk:
[Source: RBI FREE-AI Framework.pdf, Chunk #23]
4.2.3 Governance Requirements
The institution must maintain...
Step 2: Build system prompt
    ===========================
    System prompt = instructions to Claude about how to behave
    
    Why crucial?
    - Tells Claude ONLY use provided context (prevents hallucination)
    - Tells Claude to cite sources
    - Tells Claude style/tone
    - Tells Claude what to do if answer not in context
    
    Example:
    "You are a compliance assistant. Answer questions using ONLY the provided
    regulatory documents. If the answer is not in the documents, say so explicitly.
    Always cite which document you're referencing."
    
    Step 3: Call Claude Sonnet
    ==========================
    Why Claude Sonnet?
    - Fast (responds in 2-5 seconds)
    - Smart (handles complex regulatory language)
    - Good cost (₹0.003 per 1K input tokens)
    - Reliable (consistent behavior)
    
    Alternatives:
    - Claude Opus: Smarter but slower (₹0.015 per 1K)
    - Claude Haiku: Cheaper but weaker (₹0.0004 per 1K)
    
    For compliance, accuracy > speed, so Sonnet is sweet spot
    
    Step 4: LLM-as-Judge Validation
    ===============================
    Problem: How do you know Claude didn't hallucinate?
    
    Solution: Ask ANOTHER LLM to validate the answer
    
    Process:
    1. Claude generates: "RBI requires explainability in AI"
    2. Pass to validator LLM: "Is this claim supported by these chunks?"
    3. Validator returns: "✓ Supported (found on page 23)"
    
    Why this works:
    - Two LLMs are unlikely to make same hallucination
    - Validator is specifically trained to check facts
    - Gives you confidence score for answer
    
    Cost vs Benefit:
    - Cost: 2x LLM calls (1 generation + 1 validation)
    - Benefit: Confidence that answer is correct
    - BFSI requirement: Compliance answers MUST be accurate
    
    Step 5: Cost tracking
    =====================
    Log both LLM calls:
    - Generation call: tokens_input, tokens_output, cost
    - Validation call: tokens_input, tokens_output, cost
    
    Why separate logs?
    - Know which operation costs more
    - Can optimize (e.g., use cheaper model for validation)
    - Audit trail for compliance
    """
    
    def __init__(self):
        self.anthropic_client = anthropic_client
        self.cost_tracker = CostTracker()
    
    def format_context(self, retrieved_chunks: List[Dict]) -> str:
        """
        Format retrieved chunks into structured context
        
        Input: List of dicts from retrieval.py
               [
                 {"text": "...", "source": "RBI FREE-AI.pdf", "chunk_id": "chunk_23"},
                 ...
               ]
        
        Output: Formatted string with clear boundaries
        """
        formatted_chunks = []
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            formatted = f"""
[CHUNK {i}]
[Source: {chunk.get('source', 'Unknown')}]
[Retrieval Method: {chunk.get('retrieval_method', 'unknown')}]
[Relevance Score: {chunk.get('combined_score', 0):.4f}]

{chunk.get('text', '')}

---"""
            formatted_chunks.append(formatted)
        
        return "\n".join(formatted_chunks)
    
    @traceable(name="generate_answer")
    def generate_answer(self, query: str, retrieved_chunks: List[Dict]) -> Dict:
        """
        Generate answer from retrieved chunks
        
        Input:
        - query: User's question
        - retrieved_chunks: Top-k chunks from retrieval.py
        
        Output:
        {
          "answer": "The full answer text",
          "sources_cited": ["RBI FREE-AI Framework.pdf", ...],
          "confidence": 0.95,
          "validation_result": "✓ All claims validated",
          "cost_usd": 0.045,
          "generation_tokens": 150,
          "validation_tokens": 200
        }
        """
        
        start_time = time.time()
        
        print(f"\n💬 Generating answer...")
        print(f"   Query: {query}")
        print(f"   Context chunks: {len(retrieved_chunks)}")
        
        # STEP 1: Format context
        context = self.format_context(retrieved_chunks)
        
        # STEP 2: Build system prompt
        system_prompt = """You are an expert compliance assistant for Indian banking regulations.

Your role:
- Answer questions about RBI, SEBI, IRDA regulations
- Use ONLY the provided regulatory documents
- Never use general knowledge or assumptions
- Always cite which document/section you're referencing

Guidelines:
1. If the answer is in the provided documents, answer directly with citations
2. If the answer is NOT in the documents, say: "This topic is not covered in the provided documents"
3. Be concise but thorough
4. For technical terms, explain clearly
5. For ambiguous questions, list multiple interpretations if present

Format your answer with:
- Clear statement of the answer
- Citations: [See Chunk X: Document Name]
- Relevant context from regulations
- Any caveats or limitations from the source material"""
        
        user_prompt = f"""Using ONLY the provided regulatory document chunks below, answer this question:

QUESTION: {query}

REGULATORY DOCUMENTS:
{context}

---

Please answer based strictly on the provided chunks. If information is not present, state that clearly."""
        
        # STEP 3: Call Claude Sonnet for generation
        print(f"   Step 1: Calling Claude Sonnet for generation...")
        
        generation_start = time.time()
        
        response = self.anthropic_client.messages.create(
            model="claude-opus-4-1",
            max_tokens=1024,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ]
        )
        
        answer_text = response.content[0].text
        generation_time = time.time() - generation_start
        
        # Extract token usage
        generation_tokens_in = response.usage.input_tokens
        generation_tokens_out = response.usage.output_tokens
        
        # Calculate cost (Claude Sonnet pricing)
        # Input: ₹0.003 per 1K tokens
        # Output: ₹0.015 per 1K tokens
        generation_cost_usd = (
            (generation_tokens_in / 1000) * 0.003 +
            (generation_tokens_out / 1000) * 0.015
        )
        
        # Log generation cost
        self.cost_tracker.log_operation(
            operation="generation_claude_answer",
            tokens_input=generation_tokens_in,
            tokens_output=generation_tokens_out,
            model="claude-opus-4-1",
            cost_usd=generation_cost_usd
        )
        
        print(f"   ✅ Generated answer ({generation_time:.1f}s)")
        print(f"      Tokens: {generation_tokens_in} input, {generation_tokens_out} output")
        print(f"      Cost: ₹{generation_cost_usd * 83:.4f}")
        
        # STEP 4: LLM-as-Judge validation
        print(f"   Step 2: Validating answer against sources...")
        
        validation_start = time.time()
        
        validation_prompt = f"""You are a fact-checker for regulatory compliance.

Your task: Validate that EVERY claim in the answer below is supported by the source documents.

ANSWER TO VALIDATE:
{answer_text}

SOURCE DOCUMENTS:
{context}

---

For each major claim in the answer, state:
1. Is it supported by the source documents? (YES/NO)
2. Which document/chunk supports it? (if YES)
3. Any discrepancies? (if NO)

Final verdict: What percentage of claims are supported? (0-100%)"""
        
        validation_response = self.anthropic_client.messages.create(
            model="claude-opus-4-1",
            max_tokens=512,
            messages=[
                {"role": "user", "content": validation_prompt}
            ]
        )
        
        validation_result = validation_response.content[0].text
        validation_time = time.time() - validation_start
        
        # Extract validation token usage
        validation_tokens_in = validation_response.usage.input_tokens
        validation_tokens_out = validation_response.usage.output_tokens
        
        # Calculate validation cost
        validation_cost_usd = (
            (validation_tokens_in / 1000) * 0.003 +
            (validation_tokens_out / 1000) * 0.015
        )
        
        # Log validation cost
        self.cost_tracker.log_operation(
            operation="validation_answer_against_sources",
            tokens_input=validation_tokens_in,
            tokens_output=validation_tokens_out,
            model="claude-opus-4-1",
            cost_usd=validation_cost_usd
        )
        
        print(f"   ✅ Validation complete ({validation_time:.1f}s)")
        print(f"      Tokens: {validation_tokens_in} input, {validation_tokens_out} output")
        print(f"      Cost: ₹{validation_cost_usd * 83:.4f}")
        
        # STEP 5: Extract confidence score from validation
        # Simple heuristic: if validation mentions "supported", extract percentage
        confidence = 0.95
        if "0%" in validation_result or "unsupported" in validation_result.lower():
            confidence = 0.5
        elif "50%" in validation_result:
            confidence = 0.75
        elif "100%" in validation_result:
            confidence = 0.99
        
        # Extract sources cited
        sources = list(set([chunk.get('source', 'Unknown') for chunk in retrieved_chunks]))
        
        # Total cost
        total_cost_usd = generation_cost_usd + validation_cost_usd
        total_time = time.time() - start_time
        
        result = {
            "query": query,
            "answer": answer_text,
            "validation_result": validation_result,
            "sources_cited": sources,
            "confidence_score": confidence,
            "cost_usd": total_cost_usd,
            "cost_inr": total_cost_usd * 83,
            "total_time_seconds": total_time,
            "generation_tokens_in": generation_tokens_in,
            "generation_tokens_out": generation_tokens_out,
            "validation_tokens_in": validation_tokens_in,
            "validation_tokens_out": validation_tokens_out
        }
        
        return result


if __name__ == "__main__":
    from retrieval import HybridRetriever
    from ingestion import DocumentIngester
    from embeddings import EmbeddingsGenerator
    
    print("="*70)
    print("GENERATION PIPELINE — FULL TEST")
    print("="*70)
    
    # Load and setup retrieval
    print("\n📄 Loading documents...")
    ingester = DocumentIngester(chunk_size=500, overlap=50)
    chunks = ingester.ingest_documents("data/raw_docs")
    
    print("\n🔤 Creating embeddings...")
    embedder = EmbeddingsGenerator()
    embedded_chunks = embedder.embed_chunks(chunks)
    
    print("\n🔍 Setting up retrieval...")
    retriever = HybridRetriever()
    retriever.store_embeddings_in_chromadb(embedded_chunks)
    retriever.setup_bm25(embedded_chunks)
    
    # Setup generator
    print("\n💬 Setting up answer generator...")
    generator = AnswerGenerator()
    
    # Test query
    test_query = "What does RBI say about AI explainability in financial services?"
    
    print("\n" + "="*70)
    print("TESTING GENERATION PIPELINE")
    print("="*70)
    
    # Retrieve
    print(f"\n🔍 Retrieving chunks for: '{test_query}'")
    retrieved = retriever.retrieve_hybrid(test_query, top_k=3)
    
    # Generate
    print(f"\n💬 Generating answer with validation...")
    result = generator.generate_answer(test_query, retrieved)
    
    # Display result
    print("\n" + "="*70)
    print("FINAL ANSWER")
    print("="*70)
    print(f"\nQuestion: {result['query']}\n")
    print(result['answer'])
    
    print("\n" + "─"*70)
    print("VALIDATION & METADATA")
    print("─"*70)
    print(f"\nValidation Result:\n{result['validation_result']}")
    print(f"\nConfidence Score: {result['confidence_score']:.2%}")
    print(f"Sources Cited: {', '.join(result['sources_cited'])}")
    print(f"Total Cost: ₹{result['cost_inr']:.4f}")
    print(f"Total Time: {result['total_time_seconds']:.1f}s")
    print(f"\nToken Usage:")
    print(f"  Generation: {result['generation_tokens_in']} in, {result['generation_tokens_out']} out")
    print(f"  Validation: {result['validation_tokens_in']} in, {result['validation_tokens_out']} out")