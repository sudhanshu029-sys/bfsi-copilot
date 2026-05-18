"""
RAGAS EVALUATION FRAMEWORK
Measures quality of RAG pipeline using 4 metrics

WHY EVALUATE?
=============
"It works" is not enough for production systems.
You need numbers that prove it works consistently.

RAGAS gives you:
- Faithfulness: Are answers grounded in source docs?
- Answer Relevancy: Do answers address the question?
- Context Precision: Did we retrieve the RIGHT chunks?
- Context Recall: Did we find ALL relevant chunks?

These metrics let you:
1. Compare improvements ("chunking change improved faithfulness from 0.82 to 0.91")
2. Catch regressions ("last change broke context recall")
3. Prove quality to interviewers with real numbers
4. Make architectural decisions with data

HOW RAGAS WORKS:
================
Input:
- question: User's question
- answer: Your system's answer
- contexts: Retrieved chunks used to generate answer
- ground_truth: Expected correct answer (you write these)

RAGAS runs its own LLM calls to evaluate each metric.
Cost: ~₹0.50 per evaluation question
"""

import os
import json
from datetime import datetime
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

load_dotenv()

# ─────────────────────────────────────────────
# TEST QUESTIONS WITH GROUND TRUTH
# ─────────────────────────────────────────────

"""
Ground truth = What the correct answer SHOULD be.
You write these manually based on your knowledge of the documents.

Why manual?
- Automated ground truth is unreliable
- For regulatory documents, accuracy is critical
- 10 good test questions beat 50 bad ones

For production: Build 50 test Q&A pairs covering all documents
For now: 5 questions covering key RBI FREE-AI topics
"""

TEST_DATASET = [
    {
        "question": "What does RBI say about AI explainability in financial services?",
        "ground_truth": "RBI requires AI systems in financial services to be auditable and transparent. Banks must ensure AI-driven credit assessments are not black boxes, provide customers means to challenge AI decisions, and maintain audit trails for all AI-based decisions."
    },
    {
        "question": "What governance requirements does RBI have for AI adoption?",
        "ground_truth": "RBI requires financial institutions to have a board-approved AI policy covering governance, ethics and accountability. This includes a risk classification framework, a Risk Management Committee for AI risks, and potentially an AI Adoption Committee."
    },
    {
        "question": "How should banks handle data governance for AI systems?",
        "ground_truth": "Banks must maintain robust data governance frameworks across the entire data lifecycle from collection to deletion. Data used for AI must comply with DPDP Act requirements and internal policies must govern data access, usage, retention and deletion."
    },
    {
        "question": "What does RBI say about fairness in AI credit scoring?",
        "ground_truth": "RBI emphasizes that AI systems must not produce discriminatory outputs in credit scoring. Banks should use AI to accelerate financial inclusion for underserved populations and ensure fairness across all customer segments."
    },
    {
        "question": "What are RBI's requirements for AI model risk management?",
        "ground_truth": "RBI requires banks to maintain a model inventory, conduct rigorous validation and periodic testing of AI models, implement ongoing performance monitoring and internal audits. Model risk must be assessed and mitigated as part of the Risk Management Committee's responsibilities."
    }
]


def run_evaluation():
    """
    Run RAGAS evaluation on test dataset
    
    Process:
    1. For each test question:
       a. Retrieve chunks using our hybrid search
       b. Generate answer using Claude
       c. Store question, answer, contexts, ground_truth
    2. Pass all to RAGAS for evaluation
    3. RAGAS runs its own LLM calls to score each metric
    4. Return scores
    
    Cost estimate:
    - 5 questions × (retrieval ₹0.00001 + generation ₹2.37) = ~₹12
    - RAGAS evaluation: ~₹2.50
    - Total: ~₹14.50 for full evaluation run
    """
    
    print("="*70)
    print("RAGAS EVALUATION — BFSI Co-Pilot")
    print("="*70)
    print(f"\nEvaluating {len(TEST_DATASET)} test questions...")
    print("⚠️  This costs ~₹14.50 total")
    print()
    
    # Import pipeline
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from main import RAGPipeline
    from generation import AnswerGenerator
    
    # Load pipeline (no recomputation)
    print("📂 Loading pipeline state...")
    pipeline = RAGPipeline(use_saved_state=True)
    success = pipeline.load_state()
    
    if not success:
        print("❌ Pipeline state not found. Run main.py first.")
        return
    
    generator = AnswerGenerator()
    
    # Collect evaluation data
    questions = []
    answers = []
    contexts = []
    ground_truths = []
    
    for i, item in enumerate(TEST_DATASET, 1):
        question = item["question"]
        ground_truth = item["ground_truth"]
        
        print(f"📝 Question {i}/{len(TEST_DATASET)}: {question[:60]}...")
        
        # Retrieve
        retrieved = pipeline.retriever.retrieve_hybrid(question, top_k=3)
        
        # Generate
        result = generator.generate_answer(question, retrieved)
        
        # Collect
        questions.append(question)
        answers.append(result['answer'])
        contexts.append([chunk['text'] for chunk in retrieved])
        ground_truths.append(ground_truth)
        
        print(f"   ✅ Answer generated (confidence: {result['confidence_score']:.0%})")
        print(f"   💰 Cost: ₹{result['cost_inr']:.2f}")
    
    print("\n📊 Running RAGAS metrics...")
    print("   This makes additional LLM calls to evaluate quality...")
    
    # Build RAGAS dataset
    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    })
    
    # Run evaluation
    results = evaluate(
        dataset=eval_dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]
    )
    
    # Display results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    
    import numpy as np

    # Extract scores safely
    metrics = {}
    for metric_name in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        try:
            val = results[metric_name]
            if isinstance(val, list):
                metrics[metric_name] = float(np.nanmean([v for v in val if v is not None]))
            else:
                metrics[metric_name] = float(val)
        except Exception as e:
            print(f"⚠️ Could not extract {metric_name}: {e}")
            metrics[metric_name] = 0.0
        
    targets = {
        "faithfulness": 0.85,
        "answer_relevancy": 0.80,
        "context_precision": 0.75,
        "context_recall": 0.75
    }
        
    print(f"\n{'Metric':<25} {'Score':<10} {'Target':<10} {'Status'}")
    print("-"*60)
    
    for metric, score in metrics.items():
        target = targets[metric]
        status = "✅ PASS" if score >= target else "❌ FAIL"
        print(f"{metric:<25} {score:.3f}     {target:.2f}       {status}")
    
    # Save results
    eval_report = {
        "timestamp": datetime.now().isoformat(),
        "num_questions": len(TEST_DATASET),
        "metrics": metrics,
        "targets": targets,
        "passed": all(metrics[m] >= targets[m] for m in metrics)
    }
    
    os.makedirs("data", exist_ok=True)
    report_path = "data/evaluation_results.json"
    
    with open(report_path, 'w') as f:
        json.dump(eval_report, f, indent=2)
    
    print(f"\n✅ Report saved to {report_path}")
    
    overall = "✅ PASSED" if eval_report["passed"] else "❌ NEEDS IMPROVEMENT"
    print(f"\nOverall: {overall}")
    
    return eval_report


if __name__ == "__main__":
    run_evaluation()
