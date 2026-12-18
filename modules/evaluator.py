
import json
import os
import time

def generate_with_retry(model, contents, max_retries=3):
    """Retry Gemini requests when temporary service errors occur."""

    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents
            )

        except Exception as e:
            error_message = str(e)

            temporary_error = (
                "503" in error_message
                or "UNAVAILABLE" in error_message
                or "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            )

            if not temporary_error or attempt == max_retries - 1:
                raise

            time.sleep(2 ** (attempt + 1))
from config import client, GEMINI_MODEL
from modules.embeddings import generate_query_embedding
from modules.vector_store import search_vector_store


def load_evaluation_questions(
    file_path="evaluation_questions.json"
):
    """Load the evaluation questions from JSON."""

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Evaluation file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_source(source):
    """Normalize PDF filenames for comparison."""

    return os.path.basename(source).casefold().strip()


def evaluate_retrieval(index, chunks, questions, top_k=3):
    """
    Evaluate retrieval using:
    - Expected keyword coverage
    - Precision@K (unique PDF pages)
    - Recall@K (unique PDF pages)
    - Mean Reciprocal Rank (MRR)
    """

    total_tests = len(questions)

    if index is None or index.ntotal == 0 or not questions:
        return {
            "total_tests": total_tests,
            "passed": 0,
            "failed": total_tests,
            "retrieval_accuracy": 0,
            "precision_at_k": 0,
            "recall_at_k": 0,
            "mrr": 0,
            "k": 0,
            "results": []
        }

    effective_k = min(top_k, index.ntotal)

    results = []
    total_passed = 0

    precision_scores = []
    recall_scores = []
    reciprocal_ranks = []

    for item in questions:

        question = item["question"]
        expected_keywords = item.get("expected_keywords", [])

        # Generate question embedding
        query_embedding = generate_query_embedding(question)

        # Retrieve top-k chunks
        scores, indices = search_vector_store(
            index,
            query_embedding,
            top_k=effective_k
        )

        retrieved_chunks = [
            chunks[int(idx)]
            for idx in indices
            if idx != -1 and 0 <= idx < len(chunks)
        ]

        # ----------------------------------
        # 1. Keyword Coverage
        # ----------------------------------

        retrieved_text = " ".join(
            chunk["text"] for chunk in retrieved_chunks
        ).casefold()

        matched_keywords = [
            keyword
            for keyword in expected_keywords
            if keyword.casefold() in retrieved_text
        ]

        if expected_keywords:
            keyword_score = round(
                len(matched_keywords) / len(expected_keywords) * 100,
                2
            )
        else:
            keyword_score = 0

        passed = keyword_score >= 60

        if passed:
            total_passed += 1

        # ----------------------------------
        # 2. Relevant PDF Pages
        # ----------------------------------

        relevant_pages = {
    (
        normalize_source(item["source"]),
        int(page_number)
    )
    for page_number in item.get("relevant_pages", [])
}

        # ----------------------------------
        # 3. Retrieved PDF Pages
        # ----------------------------------

        retrieved_pages = []
        seen_pages = set()

        for chunk in retrieved_chunks:

            page_key = (
                normalize_source(chunk["source"]),
                int(chunk["page"])
            )

            # Keep only the first occurrence of each page
            if page_key not in seen_pages:
                seen_pages.add(page_key)

                retrieved_pages.append({
                    "source": chunk["source"],
                    "page": int(chunk["page"])
                })

        retrieved_page_keys = {
            (
                normalize_source(page["source"]),
                int(page["page"])
            )
            for page in retrieved_pages
        }

        relevant_retrieved = (
            relevant_pages.intersection(retrieved_page_keys)
        )

        # ----------------------------------
        # 4. Precision@K and Recall@K
        # ----------------------------------

        # Page-level precision among unique pages retrieved
        precision = (
            len(relevant_retrieved) / len(retrieved_pages)
            if retrieved_pages else 0
        )

        recall = (
            len(relevant_retrieved) / len(relevant_pages)
            if relevant_pages else 0
        )

        # ----------------------------------
        # 5. Reciprocal Rank
        # ----------------------------------

        reciprocal_rank = 0

        if relevant_pages:
            for rank, page in enumerate(retrieved_pages, start=1):

                page_key = (
                    normalize_source(page["source"]),
                    int(page["page"])
                )

                if page_key in relevant_pages:
                    reciprocal_rank = 1 / rank
                    break

        precision_scores.append(precision)
        recall_scores.append(recall)
        reciprocal_ranks.append(reciprocal_rank)

        results.append({
            "question": question,
            "expected_keywords": expected_keywords,
            "matched_keywords": matched_keywords,
            "keyword_score": keyword_score,
            "status": "PASS" if passed else "FAIL",
            "relevant_pages": [
                {
                    "source": source,
                    "page": page
                }
                for source, page in sorted(relevant_pages)
            ],
            "retrieved_pages": retrieved_pages,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "reciprocal_rank": reciprocal_rank
        })

    # ----------------------------------
    # Aggregate Metrics
    # ----------------------------------

    average_precision = (
        sum(precision_scores) / len(precision_scores)
        if precision_scores else 0
    )

    average_recall = (
        sum(recall_scores) / len(recall_scores)
        if recall_scores else 0
    )

    mrr = (
        sum(reciprocal_ranks) / len(reciprocal_ranks)
        if reciprocal_ranks else 0
    )

    retrieval_accuracy = (
        round(total_passed / total_tests * 100, 2)
        if total_tests else 0
    )

    return {
        "total_tests": total_tests,
        "passed": total_passed,
        "failed": total_tests - total_passed,
        "retrieval_accuracy": retrieval_accuracy,
        "precision_at_k": average_precision,
        "recall_at_k": average_recall,
        "mrr": mrr,
        "k": effective_k,
        "results": results
    }


def evaluate_answer(question, generated_answer, expected_answer):
    """
    Evaluate the generated answer using Gemini.
    Returns a score out of 10 and feedback.
    """

    prompt = f"""
You are an evaluator for a Retrieval-Augmented Generation chatbot.

Evaluate the generated answer against the expected answer.

QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

GENERATED ANSWER:
{generated_answer}

Evaluate based on:
1. Factual correctness
2. Relevance to the question
3. Completeness
4. Clarity

Give a score from 0 to 10.

Return your response in this exact format:

SCORE: <number>
FEEDBACK: <short explanation>
"""

    response = generate_with_retry(
    GEMINI_MODEL,
    prompt
)

    response_text = response.text or ""

    score = 0
    feedback = response_text

    for line in response_text.splitlines():

        if line.upper().startswith("SCORE:"):
            try:
                score = float(
                    line.split(":", 1)[1].strip().split("/")[0]
                )
                score = max(0, min(10, score))
            except ValueError:
                score = 0

        elif line.upper().startswith("FEEDBACK:"):
            feedback = line.split(":", 1)[1].strip()

    return {
        "score": score,
        "feedback": feedback
    }


def evaluate_answers(answer_test_results, questions):
    """Evaluate all generated answers."""

    results = []
    total_score = 0

    expected_answers = {
        item["question"]: item.get("expected_answer", "")
        for item in questions
    }

    for item in answer_test_results:

        question = item["question"]
        generated_answer = item.get("generated_answer") or ""

        expected_answer = expected_answers.get(question, "")

        evaluation = evaluate_answer(
            question,
            generated_answer,
            expected_answer
        )

        total_score += evaluation["score"]

        results.append({
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": generated_answer,
            "score": evaluation["score"],
            "feedback": evaluation["feedback"]
        })

    total_tests = len(results)

    average_score = (
        round(total_score / total_tests, 2)
        if total_tests else 0
    )

    return {
        "total_tests": total_tests,
        "average_score": average_score,
        "results": results
    }
