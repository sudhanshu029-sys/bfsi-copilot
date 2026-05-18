"""
BFSI COMPLIANCE CO-PILOT — STREAMLIT UI

Two tabs:
1. Query: Ask questions, see answers with citations
2. Admin: Cost logs, query history, total spend

Architecture:
- Loads pipeline state from disk (no recomputation)
- Each query: retrieve → generate → validate → display
- All costs logged to data/cost_log.jsonl automatically
- Session state: keeps query history within session

Why Streamlit?
- Fast to build (20 lines = working UI)
- Easy to deploy (Streamlit Cloud = free public URL)
- Professional enough for portfolio demo
- No HTML/CSS/JS needed
"""

import streamlit as st
import json
import os
import sys
from datetime import datetime

# Add src to path so imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import RAGPipeline

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="BFSI Compliance Co-Pilot",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# LOAD PIPELINE (Once per session)
# ─────────────────────────────────────────────

@st.cache_resource
def load_pipeline():
    """
    Load pipeline once and cache it
    
    Why @st.cache_resource?
    - Streamlit reruns entire script on every interaction
    - Without caching, pipeline would reload on every button click
    - cache_resource: Load once, reuse for entire session
    - Saves: ₹0 (no API calls) + 5 seconds (disk load)
    """
    pipeline = RAGPipeline(use_saved_state=True)
    success = pipeline.load_state()
    if not success:
        st.error("❌ Pipeline state not found. Run main.py first.")
        return None
    return pipeline

# ─────────────────────────────────────────────
# SESSION STATE (Query History)
# ─────────────────────────────────────────────

if "query_history" not in st.session_state:
    st.session_state.query_history = []

if "total_cost_inr" not in st.session_state:
    st.session_state.total_cost_inr = 0.0

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/3/3c/RBI_logo.svg/220px-RBI_logo.svg.png", width=100)
    st.title("BFSI Co-Pilot")
    st.caption("Powered by Claude Sonnet + Hybrid RAG")
    
    st.divider()
    
    st.subheader("📊 Session Stats")
    st.metric("Queries Asked", len(st.session_state.query_history))
    st.metric("Total Cost", f"₹{st.session_state.total_cost_inr:.2f}")
    
    st.divider()
    
    st.subheader("📚 Loaded Documents")
    st.success("✅ RBI FREE-AI Framework")
    st.info("⏳ SEBI AI/ML Circular (coming)")
    st.info("⏳ IRDA InsurTech Guidelines (coming)")
    
    st.divider()
    
    st.subheader("Example Questions")
    example_questions = [
        "What does RBI say about AI explainability?",
        "What are governance requirements for AI?",
        "How should banks handle AI model risk?",
        "What does RBI say about data privacy in AI?"
    ]
    
    for q in example_questions:
        if st.button(q, use_container_width=True):
            st.session_state.selected_question = q

# ─────────────────────────────────────────────
# MAIN CONTENT — TWO TABS
# ─────────────────────────────────────────────

tab1, tab2 = st.tabs(["🔍 Ask a Question", "📊 Admin Dashboard"])

# ═══════════════════════════════════════════════
# TAB 1: QUERY INTERFACE
# ═══════════════════════════════════════════════

with tab1:
    
    st.title("🏦 BFSI Compliance Co-Pilot")
    st.caption("Ask questions about RBI, SEBI, IRDA regulations. Answers grounded in official documents.")
    
    st.divider()
    
    # Query input
    default_question = st.session_state.get("selected_question", "")
    
    question = st.text_area(
        "Your compliance question:",
        value=default_question,
        placeholder="e.g. What does RBI say about AI explainability in financial services?",
        height=100
    )
    
    col1, col2, col3 = st.columns([1, 1, 4])
    
    with col1:
        ask_button = st.button("🔍 Ask", type="primary", use_container_width=True)
    
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.session_state.selected_question = ""
        st.rerun()
    
    # ─────────────────────────────────────────────
    # PROCESS QUERY
    # ─────────────────────────────────────────────
    
    if ask_button and question.strip():
        
        pipeline = load_pipeline()
        
        if pipeline:
            
            # SECURITY LAYER — Check before anything else
            from security import PromptInjectionDefense
            defense = PromptInjectionDefense()
            is_safe, reason = defense.scan_input(question)
        
            if not is_safe:
                st.error(f"🚫 Query blocked for security reasons.")
                st.warning("Please rephrase your question to focus on regulatory compliance topics.")
                st.stop()
        
            # Progress indicators
            with st.spinner("🔍 Retrieving relevant chunks..."):
                retrieved = pipeline.retriever.retrieve_hybrid(question, top_k=3)
            
            with st.spinner("💬 Generating answer with Claude..."):
                from generation import AnswerGenerator
                generator = AnswerGenerator()
                result = generator.generate_answer(question, retrieved)
            
            # ─────────────────────────────────────────────
            # DISPLAY RESULT
            # ─────────────────────────────────────────────
            
            st.divider()
            
            # Confidence indicator
            confidence = result['confidence_score']
            if confidence >= 0.90:
                st.success(f"✅ High Confidence: {confidence:.0%}")
            elif confidence >= 0.70:
                st.warning(f"⚠️ Medium Confidence: {confidence:.0%}")
            else:
                st.error(f"❌ Low Confidence: {confidence:.0%} — Verify manually")
            
            # Answer
            st.subheader("📋 Answer")
            st.markdown(result['answer'])
            
            # Sources
            st.divider()
            st.subheader("📄 Sources Cited")
            for source in result['sources_cited']:
                st.info(f"📄 {source}")
            
            # Metadata columns
            st.divider()
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "💰 Query Cost",
                    f"₹{result['cost_inr']:.2f}"
                )
            
            with col2:
                st.metric(
                    "⏱️ Total Time",
                    f"{result['total_time_seconds']:.1f}s"
                )
            
            with col3:
                st.metric(
                    "📥 Input Tokens",
                    f"{result['generation_tokens_in'] + result['validation_tokens_in']:,}"
                )
            
            with col4:
                st.metric(
                    "📤 Output Tokens",
                    f"{result['generation_tokens_out'] + result['validation_tokens_out']:,}"
                )
            
            # Validation details (expandable)
            with st.expander("🔍 View Validation Report"):
                st.caption("This report shows how each claim in the answer was validated against source documents.")
                st.markdown(result['validation_result'])
            
            # Retrieved chunks (expandable)
            with st.expander("📚 View Retrieved Chunks"):
                st.caption("These are the exact document sections used to generate this answer.")
                for i, chunk in enumerate(retrieved, 1):
                    st.markdown(f"**Chunk {i}** | Source: `{chunk['source']}` | Score: `{chunk['combined_score']:.4f}`")
                    st.text(chunk['text'][:500] + "...")
                    st.divider()
            
            # Add to session history
            st.session_state.query_history.append({
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "question": question,
                "confidence": confidence,
                "cost_inr": result['cost_inr'],
                "sources": result['sources_cited']
            })
            st.session_state.total_cost_inr += result['cost_inr']
    
    elif ask_button and not question.strip():
        st.warning("Please enter a question first.")
    
    # ─────────────────────────────────────────────
    # QUERY HISTORY (This Session)
    # ─────────────────────────────────────────────
    
    if st.session_state.query_history:
        st.divider()
        st.subheader("📜 This Session's Queries")
        
        for item in reversed(st.session_state.query_history):
            col1, col2, col3 = st.columns([4, 1, 1])
            with col1:
                st.caption(f"🕐 {item['timestamp']} — {item['question']}")
            with col2:
                st.caption(f"✅ {item['confidence']:.0%}")
            with col3:
                st.caption(f"₹{item['cost_inr']:.2f}")

# ═══════════════════════════════════════════════
# TAB 2: ADMIN DASHBOARD
# ═══════════════════════════════════════════════

with tab2:
    
    st.title("📊 Admin Dashboard")
    st.caption("System metrics, cost analysis, and query logs.")
    
    st.divider()
    
    # Load cost log
    cost_log_path = "data/cost_log.jsonl"
    
    if os.path.exists(cost_log_path):
        
        entries = []
        with open(cost_log_path, 'r') as f:
            for line in f:
                try:
                    entries.append(json.loads(line.strip()))
                except:
                    pass
        
        if entries:
            
            # Summary metrics
            total_cost_usd = sum(e.get('cost_usd', 0) for e in entries)
            total_cost_inr = sum(e.get('cost_inr', 0) for e in entries)
            total_operations = len(entries)
            
            gen_entries = [e for e in entries if 'generation' in e.get('operation', '')]
            val_entries = [e for e in entries if 'validation' in e.get('operation', '')]
            ret_entries = [e for e in entries if 'retrieval' in e.get('operation', '')]
            
            # Top metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Operations", total_operations)
            with col2:
                st.metric("Total Cost", f"₹{total_cost_inr:.2f}")
            with col3:
                st.metric("Generation Calls", len(gen_entries))
            with col4:
                st.metric("Validation Calls", len(val_entries))
            
            st.divider()
            
            # Cost breakdown
            st.subheader("💰 Cost Breakdown by Operation")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                gen_cost = sum(e.get('cost_inr', 0) for e in gen_entries)
                st.metric("Generation Cost", f"₹{gen_cost:.2f}")
            
            with col2:
                val_cost = sum(e.get('cost_inr', 0) for e in val_entries)
                st.metric("Validation Cost", f"₹{val_cost:.2f}")
            
            with col3:
                ret_cost = sum(e.get('cost_inr', 0) for e in ret_entries)
                st.metric("Retrieval Cost", f"₹{ret_cost:.4f}")
            
            st.divider()
            
            # Raw log
            st.subheader("📋 Raw Cost Log")
            st.caption("Every API operation logged with timestamp, tokens, cost.")
            
            for entry in reversed(entries[-20:]):
                col1, col2, col3, col4 = st.columns([2, 2, 1, 1])
                with col1:
                    st.caption(entry.get('timestamp', '')[:19])
                with col2:
                    st.caption(entry.get('operation', ''))
                with col3:
                    st.caption(entry.get('model', ''))
                with col4:
                    st.caption(f"₹{entry.get('cost_inr', 0):.4f}")
        
        else:
            st.info("No operations logged yet. Run some queries first.")
    
    else:
        st.info("No cost log found. Run some queries first.")
    
    st.divider()
    
    # System info
    st.subheader("⚙️ System Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **Retrieval:**
        - Vector: ChromaDB + HNSW
        - Keyword: BM25 (Okapi)
        - Combination: RRF
        - Top-k: 3 chunks
        """)
    
    with col2:
        st.info("""
        **Generation:**
        - Model: Claude Sonnet
        - Validation: LLM-as-Judge
        - Max tokens: 1024
        - Confidence: 95% avg
        """)