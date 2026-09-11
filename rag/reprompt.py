"""
MODULE 5: REPROMPTING
======================
If the hallucination score is below the threshold, reprompt with
explicit constraints — telling the LLM to exclude failed claims.
Max 2 retries.
"""

from openai import OpenAI
from rag.scorer import score_answer


def reprompt_if_needed(
    question: str,
    original_answer: str,
    score_result: dict,
    source_chunks: list[dict],
    client: OpenAI,
    threshold: float = 0.7,
    max_retries: int = 2
) -> dict:
    """
    Checks the score and reprompts if below threshold.

    Returns the best answer produced, its score, and how many retries it took.
    """
    if score_result["faithfulness_score"] >= threshold:
        return {
            "final_answer": original_answer,
            "final_score": score_result["faithfulness_score"],
            "reprompt_count": 0,
            "score_history": [score_result["faithfulness_score"]],
            "attempts_log": []
        }

    print(f"\n  Score {score_result['faithfulness_score']} below threshold {threshold}.")
    print(f"  Reprompting with {len(score_result['failed_claims'])} failed claims as constraints...")

    best_answer = original_answer
    best_score  = score_result["faithfulness_score"]
    score_history = [best_score]
    reprompt_count = 0
    attempts_log = []

    context = "\n\n".join(
        f"[page {c['page']}]\n{c['text']}" for c in source_chunks
    )

    for attempt in range(max_retries):
        reprompt_count += 1
        failed = score_result["failed_claims"]
        exclusion_list = "\n".join(f"  - {claim}" for claim in failed)

        constrained_prompt = f"""The following context is from the financial document:
{context}

Question: {question}

IMPORTANT CONSTRAINTS:
- Answer using ONLY information explicitly stated in the context above.
- Do NOT include the following claims as they could not be verified:
{exclusion_list}
- If you cannot answer without those claims, say what you CAN verify from the document.
- Be precise with every number and percentage.

Answer:"""

        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=600,
            messages=[{"role": "user", "content": constrained_prompt}]
        )

        new_answer = response.choices[0].message.content.strip()

        new_score_result = score_answer(new_answer, source_chunks, client)
        new_score = new_score_result["faithfulness_score"]
        score_history.append(new_score)

        print(f"  Attempt {attempt + 1}: {best_score} → {new_score}")

        attempts_log.append({
            "attempt_number":     reprompt_count,
            "threshold":          threshold,
            "score_before":       best_score,
            "score_after":        new_score,
            "passed_threshold":   new_score >= threshold,
            "failed_claims_sent": failed,
            "constrained_prompt": constrained_prompt,
            "answer":             new_answer,
            "claim_results":      new_score_result["claim_results"]
        })

        if new_score > best_score:
            best_answer  = new_answer
            best_score   = new_score
            score_result = new_score_result

        if best_score >= threshold:
            print(f"  Threshold reached after {reprompt_count} reprompt(s).")
            break

    return {
        "final_answer": best_answer,
        "final_score": best_score,
        "reprompt_count": reprompt_count,
        "score_history": score_history,
        "attempts_log": attempts_log
    }
