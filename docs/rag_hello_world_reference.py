import os
from dotenv import load_dotenv
import fitz
import tiktoken
from openai import OpenAI
from anthropic import Anthropic
import chromadb

load_dotenv()

print("="*70)
print("RAG Hello World: Complete End-to-End Pipeline")
print("="*70)

# Stage 1-2: Load and chunk
pdf_path = "data/raw_docs/sample_regulation.pdf"
doc = fitz.open(pdf_path)

full_text = ""
for page in doc:
    full_text += page.get_text()

encoder = tiktoken.encoding_for_model("gpt-3.5-turbo")
tokens = encoder.encode(full_text)

CHUNK_SIZE = 500
OVERLAP = 50
STRIDE = CHUNK_SIZE - OVERLAP

chunks = []
for i in range(0, len(tokens), STRIDE):
    chunk_tokens = tokens[i:i + CHUNK_SIZE]
    chunk_text = encoder.decode(chunk_tokens)
    chunks.append(chunk_text)

print(f"\n✅ Stage 1-2: Loaded PDF, created {len(chunks)} chunks")

# Stage 3: Create embeddings
print("\n📊 Stage 3: Creating embeddings...")
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

embeddings = []
for i, chunk in enumerate(chunks[:5]):
    response = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=chunk
    )
    embedding = response.data[0].embedding
    embeddings.append(embedding)

print(f"✅ Stage 3: Created {len(embeddings)} embeddings")

# Stage 4: Store in ChromaDB
print("\n🗄️  Stage 4: Storing in ChromaDB...")
chroma_client = chromadb.Client()

collection = chroma_client.create_collection(
    name="rag_hello_world",
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=[f"chunk_{i}" for i in range(len(embeddings))],
    embeddings=embeddings,
    documents=[chunks[i] for i in range(len(embeddings))],
    metadatas=[{"source": "sample_regulation.pdf", "chunk_idx": i} for i in range(len(embeddings))]
)

print(f"✅ Stage 4: Stored {len(embeddings)} vectors in ChromaDB")

# Stage 5: Retrieval + Generation
print("\n🔍 Stage 5: Retrieval + Generation...")

# User question
user_question = "What are the main risks associated with crypto and DeFi?"

# 5a: Embed the question
question_response = openai_client.embeddings.create(
    model="text-embedding-3-small",
    input=user_question
)
question_embedding = question_response.data[0].embedding

# 5b: Retrieve similar chunks
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3  # Get top 3 most similar chunks
)

retrieved_chunks = results["documents"][0]
retrieved_ids = results["ids"][0]

print(f"✅ Retrieved {len(retrieved_chunks)} relevant chunks:")
for idx, chunk_id in enumerate(retrieved_ids):
    print(f"   {idx+1}. {chunk_id}")

# 5c: Generate answer with Claude
print("\n💬 Generating answer with Claude...")

context = "\n\n---\n\n".join(retrieved_chunks)

system_prompt = """You are a helpful assistant analyzing regulatory documents. 
Answer the user's question based ONLY on the provided context. 
If the answer is not in the context, say so clearly.
Always cite which chunk you're referencing."""

user_prompt = f"""Context from regulatory document:

{context}

---

Question: {user_question}

Please answer based only on the context provided."""

anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

response = anthropic_client.messages.create(
    model="claude-opus-4-1",
    max_tokens=1024,
    system=system_prompt,
    messages=[
        {"role": "user", "content": user_prompt}
    ]
)

answer = response.content[0].text

print(f"\n✅ Answer generated successfully")
print("\n" + "="*70)
print("FINAL ANSWER:")
print("="*70)
print(f"\nQuestion: {user_question}\n")
print(answer)
print("\n" + "="*70)
print("RAG Pipeline Test: COMPLETE SUCCESS ✅")
print("="*70)