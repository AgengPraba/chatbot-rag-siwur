"""
RAGAS Evaluation Script for SIWUR RAG Chatbot
Menggunakan 4 metrik: ContextPrecision, ContextRecall, Faithfulness, AnswerRelevancy
"""

import os
import sys
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from core.config import settings
from core.adaptive_rag import get_adaptive_rag

def load_evaluation_dataset(csv_path: str, limit: int = None) -> pd.DataFrame:
    """Load evaluation dataset from CSV"""
    df = pd.read_csv(csv_path)
    if limit:
        df = df.head(limit)
    return df

def generate_responses(
    questions: List[str],
    toko_id: int = 1
) -> List[Dict[str, Any]]:
    """Generate responses using RAG pipeline with full context"""
    rag = get_adaptive_rag()
    results = []
    
    for i, question in enumerate(questions):
        print(f"Processing {i+1}/{len(questions)}: {question[:50]}...")
        
        try:
            result = rag.run(question, toko_id)
            
            # Use contexts directly from RAG result (now included in return)
            contexts = result.get("contexts", [])
            if not contexts:
                contexts = ["Tidak ada konteks tersedia."]
            
            results.append({
                "question": question,
                "answer": result["answer"],
                "contexts": contexts,
                "datasource": result["datasource"],
                "documents_count": result["documents_count"],
            })
        except Exception as e:
            print(f"Error processing question: {e}")
            results.append({
                "question": question,
                "answer": f"Error: {str(e)}",
                "contexts": ["Error retrieving context"],
                "datasource": "error",
                "documents_count": 0,
            })
    
    return results

def run_ragas_evaluation(
    responses: List[Dict],
    ground_truths: List[str],
    api_key: str = None
) -> Dict[str, Any]:
    """Run RAGAS evaluation with 4 metrics"""
    try:
        from ragas import evaluate
        from ragas.metrics import (
            ContextPrecision,
            ContextRecall,
            Faithfulness,
            AnswerRelevancy,
        )
        from datasets import Dataset
        
        print("\nPreparing RAGAS dataset...")
        
        # Prepare dataset for RAGAS
        data = {
            "question": [r["question"] for r in responses],
            "answer": [r["answer"] for r in responses],
            "contexts": [r["contexts"] for r in responses],
            "ground_truth": ground_truths,
        }
        
        dataset = Dataset.from_dict(data)
        print(f"Dataset prepared: {len(dataset)} samples")
        
        api_key = api_key or settings.gemini_api_key
        
        print("\nInitializing RAGAS with OpenRouter/Gemini...")
        
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from langchain_huggingface import HuggingFaceEmbeddings
        
        llm = ChatOpenAI(
            model="google/gemini-2.0-flash-001",
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0,
            default_headers={
                "HTTP-Referer": "https://siwur.app",
                "X-Title": "SIWUR RAG Evaluation",
            }
        )
        
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        print("Running RAGAS evaluation with 4 metrics...")
        print("Metrics: ContextPrecision, ContextRecall, Faithfulness, AnswerRelevancy")
        
        result = evaluate(
            dataset,
            metrics=[
                ContextPrecision(),
                ContextRecall(),
                Faithfulness(),
                AnswerRelevancy(),
            ],
            llm=llm,
            embeddings=embeddings,
        )
        
        # Extract per-sample scores
        per_sample_scores = []
        if hasattr(result, 'to_pandas'):
            result_df = result.to_pandas()
            for idx in range(len(result_df)):
                per_sample_scores.append({
                    "context_precision": float(result_df.iloc[idx]["context_precision"]) if "context_precision" in result_df.columns else 0.0,
                    "context_recall": float(result_df.iloc[idx]["context_recall"]) if "context_recall" in result_df.columns else 0.0,
                    "faithfulness": float(result_df.iloc[idx]["faithfulness"]) if "faithfulness" in result_df.columns else 0.0,
                    "answer_relevancy": float(result_df.iloc[idx]["answer_relevancy"]) if "answer_relevancy" in result_df.columns else 0.0,
                })
        
        return {
            "context_precision": float(result["context_precision"]),
            "context_recall": float(result["context_recall"]),
            "faithfulness": float(result["faithfulness"]),
            "answer_relevancy": float(result["answer_relevancy"]),
            "method": "ragas",
            "details": result.to_pandas().to_dict() if hasattr(result, 'to_pandas') else None,
            "per_sample_scores": per_sample_scores,
        }
        
    except ImportError as e:
        print(f"RAGAS import error: {e}")
        print("Running fallback simple evaluation...")
        return run_simple_evaluation(responses, ground_truths)
    except Exception as e:
        print(f"RAGAS evaluation failed: {e}")
        print("Running fallback simple evaluation...")
        simple_scores = run_simple_evaluation(responses, ground_truths)
        simple_scores["error"] = str(e)
        return simple_scores

def run_simple_evaluation(
    responses: List[Dict],
    ground_truths: List[str]
) -> Dict[str, float]:
    """Fallback simple evaluation using keyword matching and heuristics"""
    scores = {
        "context_precision": [],
        "context_recall": [],
        "faithfulness": [],
        "answer_relevancy": [],
    }
    
    common_words = {"yang", "dan", "di", "ke", "dari", "untuk", "dengan", "adalah", 
                    "ini", "itu", "ada", "tidak", "pada", "akan", "dapat", "bisa",
                    "jika", "maka", "atau", "serta", "dalam", "oleh", "agar", "karena"}
    
    for response, ground_truth in zip(responses, ground_truths):
        answer = response["answer"].lower()
        truth = ground_truth.lower()
        contexts = " ".join(response["contexts"]).lower()
        
        truth_words = set(truth.split()) - common_words
        answer_words = set(answer.split()) - common_words
        context_words = set(contexts.split()) - common_words
        
        # Context Precision
        if context_words:
            relevant_context = len(context_words & truth_words) / len(context_words)
            scores["context_precision"].append(min(relevant_context * 2, 1.0))
        else:
            scores["context_precision"].append(0.0)
        
        # Context Recall
        if truth_words:
            context_coverage = len(truth_words & context_words) / len(truth_words)
            scores["context_recall"].append(context_coverage)
        else:
            scores["context_recall"].append(0.5)
        
        # Faithfulness
        if answer_words and context_words:
            answer_from_context = len(answer_words & context_words) / len(answer_words)
            scores["faithfulness"].append(min(answer_from_context * 1.5, 1.0))
        else:
            scores["faithfulness"].append(0.3)
        
        # Answer Relevancy
        if truth_words and answer_words:
            relevancy = len(truth_words & answer_words) / len(truth_words)
            if len(answer) > 50 and "error" not in answer and "maaf" not in answer[:50].lower():
                relevancy = min(relevancy + 0.3, 1.0)
            scores["answer_relevancy"].append(relevancy)
        else:
            scores["answer_relevancy"].append(0.2)
    
    # Create per-sample scores list
    per_sample_scores = []
    for i in range(len(scores["context_precision"])):
        per_sample_scores.append({
            "context_precision": scores["context_precision"][i],
            "context_recall": scores["context_recall"][i],
            "faithfulness": scores["faithfulness"][i],
            "answer_relevancy": scores["answer_relevancy"][i],
        })
    
    return {
        "context_precision": sum(scores["context_precision"]) / len(scores["context_precision"]) if scores["context_precision"] else 0,
        "context_recall": sum(scores["context_recall"]) / len(scores["context_recall"]) if scores["context_recall"] else 0,
        "faithfulness": sum(scores["faithfulness"]) / len(scores["faithfulness"]) if scores["faithfulness"] else 0,
        "answer_relevancy": sum(scores["answer_relevancy"]) / len(scores["answer_relevancy"]) if scores["answer_relevancy"] else 0,
        "method": "simple_fallback",
        "per_sample_scores": per_sample_scores,
    }

def calculate_category_scores(results_df: pd.DataFrame, responses: List[Dict], ground_truths: List[str]) -> Dict:
    """Calculate scores per category"""
    category_scores = {}
    
    for category in results_df["category"].unique():
        cat_mask = results_df["category"] == category
        cat_indices = [i for i, m in enumerate(cat_mask) if m]
        
        cat_responses = [responses[i] for i in cat_indices]
        cat_truths = [ground_truths[i] for i in cat_indices]
        
        if cat_responses:
            scores = run_simple_evaluation(cat_responses, cat_truths)
            category_scores[category] = {
                "count": len(cat_responses),
                "context_precision": scores["context_precision"],
                "context_recall": scores["context_recall"],
                "faithfulness": scores["faithfulness"],
                "answer_relevancy": scores["answer_relevancy"],
            }
    
    return category_scores

def main(limit: int = None):
    """Main evaluation function"""
    print("=" * 70)
    print("SIWUR RAG Chatbot - RAGAS Evaluation")
    print("Metrics: ContextPrecision, ContextRecall, Faithfulness, AnswerRelevancy")
    print("=" * 70)
    
    dataset_path = Path(__file__).parent / "ragas_evaluation_dataset.csv"
    output_dir = Path(__file__).parent / "evaluation_results"
    output_dir.mkdir(exist_ok=True)
    
    toko_id = 1
    
    print(f"\nLoading dataset from {dataset_path}...")
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        return None
    
    df = load_evaluation_dataset(str(dataset_path), limit=limit)
    print(f"Loaded {len(df)} questions" + (f" (limited from 50)" if limit else ""))
    
    print("\nCategory distribution:")
    print(df["category"].value_counts())
    
    print("\n" + "=" * 70)
    print("Generating responses from RAG pipeline...")
    print("=" * 70)
    
    responses = generate_responses(df["question"].tolist(), toko_id=toko_id)
    
    print("\n" + "=" * 70)
    print("Running RAGAS evaluation...")
    print("=" * 70)
    
    scores = run_ragas_evaluation(responses, df["ground_truth"].tolist())
    
    category_scores = calculate_category_scores(df, responses, df["ground_truth"].tolist())
    
    difficulty_scores = {}
    for difficulty in df["difficulty"].unique():
        diff_mask = df["difficulty"] == difficulty
        diff_indices = [i for i, m in enumerate(diff_mask) if m]
        diff_responses = [responses[i] for i in diff_indices]
        diff_truths = [df["ground_truth"].iloc[i] for i in diff_indices]
        
        if diff_responses:
            diff_scores = run_simple_evaluation(diff_responses, diff_truths)
            difficulty_scores[difficulty] = {
                "count": len(diff_responses),
                **{k: v for k, v in diff_scores.items() if k != "method"}
            }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Get per-sample scores from evaluation result
    per_sample_scores = scores.get("per_sample_scores", [])
    
    # If no per-sample scores, create default values
    if not per_sample_scores:
        per_sample_scores = [{"context_precision": 0.0, "context_recall": 0.0, "faithfulness": 0.0, "answer_relevancy": 0.0} for _ in responses]
    
    results_df = pd.DataFrame({
        "question": [r["question"] for r in responses],
        "answer": [r["answer"] for r in responses],
        "contexts": [" | ".join(r["contexts"][:2]) for r in responses],
        "ground_truth": df["ground_truth"].tolist(),
        "category": df["category"].tolist(),
        "difficulty": df["difficulty"].tolist(),
        "datasource": [r["datasource"] for r in responses],
        "documents_count": [r["documents_count"] for r in responses],
        "context_precision": [s["context_precision"] for s in per_sample_scores],
        "context_recall": [s["context_recall"] for s in per_sample_scores],
        "faithfulness": [s["faithfulness"] for s in per_sample_scores],
        "answer_relevancy": [s["answer_relevancy"] for s in per_sample_scores]
    })
    
    results_path = output_dir / f"ragas_evaluation_{timestamp}.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nDetailed results saved to: {results_path}")
    
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Evaluation method: {scores.get('method', 'unknown')}")
    print(f"Total questions: {len(df)}")
    
    print("\n" + "-" * 40)
    print("RAGAS METRICS (Overall):")
    print("-" * 40)
    print(f"  Context Precision : {scores.get('context_precision', 0):.4f}")
    print(f"  Context Recall    : {scores.get('context_recall', 0):.4f}")
    print(f"  Faithfulness      : {scores.get('faithfulness', 0):.4f}")
    print(f"  Answer Relevancy  : {scores.get('answer_relevancy', 0):.4f}")
    
    if "error" in scores:
        print(f"\nWarning: {scores['error']}")
    
    print("\n" + "-" * 40)
    print("Results by Category:")
    print("-" * 40)
    for category, cat_scores in sorted(category_scores.items()):
        print(f"\n{category.upper()} ({cat_scores['count']} questions):")
        print(f"  Context Precision : {cat_scores['context_precision']:.4f}")
        print(f"  Context Recall    : {cat_scores['context_recall']:.4f}")
        print(f"  Faithfulness      : {cat_scores['faithfulness']:.4f}")
        print(f"  Answer Relevancy  : {cat_scores['answer_relevancy']:.4f}")
    
    print("\n" + "-" * 40)
    print("Results by Difficulty:")
    print("-" * 40)
    for difficulty, diff_scores in sorted(difficulty_scores.items()):
        print(f"\n{difficulty.upper()} ({diff_scores['count']} questions):")
        print(f"  Context Precision : {diff_scores['context_precision']:.4f}")
        print(f"  Context Recall    : {diff_scores['context_recall']:.4f}")
        print(f"  Faithfulness      : {diff_scores['faithfulness']:.4f}")
        print(f"  Answer Relevancy  : {diff_scores['answer_relevancy']:.4f}")
    
    print("\n" + "=" * 70)
    print("Evaluation complete!")
    print("=" * 70)
    
    return {
        "scores": scores,
        "category_scores": category_scores,
        "difficulty_scores": difficulty_scores,
        "results_path": str(results_path),
        "total_questions": len(df),
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAGAS Evaluation for SIWUR Chatbot")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions")
    args = parser.parse_args()
    
    main(limit=args.limit)
