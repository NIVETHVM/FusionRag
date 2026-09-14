"""
MODULE 3: HALLUCINATION SCORING
================================
Breaks the LLM answer into individual claims and verifies each one
against the source document chunks.

FAITHFULNESS SCORE = verified_claims / total_claims
If score < threshold → trigger reprompt (Module 5)
"""

from openai import OpenAI
import re


def empty_score(reason: str) -> dict:
    return {
        "faithfulness_score": 0.0,
        "total_claims": 0,
        "supported": 0,
        "contradicted": 0,
        "not_found": 0,
        "claim_results": [],
        "failed_claims": [],
        "skipped_reason": reason
    }


def extract_claims(answer: str, client: OpenAI) -> list[str]:
    """
    Uses GPT-4o to break an answer into individual verifiable claims.
    Returns a list of atomic fact strings.
    """
    prompt = f"""Break this answer into individual, atomic, verifiable claims.
Each claim should be one specific fact that could be checked against a document.
Focus on: numbers, percentages, names, dates, and specific assertions.
Ignore vague statements like "the company faces challenges".

Answer to break down:
{answer}

Return ONLY a numbered list of claims, one per line. No preamble.
Example format:
1. Revenue was $383.3 billion
2. Revenue grew 8% year-over-year
3. Tim Cook is the CEO"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )
    except Exception as exc:
        print(f"  Claim extraction failed: {exc}")
        return []

    raw = response.choices[0].message.content.strip()

    claims = []
    for line in raw.split("\n"):
        line = line.strip()
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line)
        if cleaned and len(cleaned) > 10:
            claims.append(cleaned)

    return claims


def verify_claim(claim: str, source_chunks: list[dict], client: OpenAI) -> dict:
    """
    Checks one claim against the retrieved source chunks using GPT-4o as judge.

    Returns verdict: SUPPORTED | CONTRADICTED | NOT_FOUND
    Numbers must match exactly — $383.3B is not the same as $384B.
    """
    source_text = ""
    for i, chunk in enumerate(source_chunks):
        source_text += f"\n[Source {i+1}, page {chunk['page']}]\n{chunk['text']}\n"

    prompt = f"""You are a fact-checker for financial documents.

Given ONLY the source passages below, determine if the claim is:
- SUPPORTED: the source explicitly states this (numbers must match exactly)
- CONTRADICTED: the source states something different
- NOT_FOUND: the source does not contain enough information to verify this

Be strict about numbers and percentages — $383.3B is NOT the same as $384B.

SOURCE PASSAGES:
{source_text}

CLAIM TO VERIFY:
"{claim}"

Respond in exactly this format:
VERDICT: [SUPPORTED|CONTRADICTED|NOT_FOUND]
EVIDENCE: [quote the specific source text that led to your verdict, or "none found"]
CONFIDENCE: [0.0-1.0]"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )
    except Exception as exc:
        return {
            "claim": claim,
            "verdict": "NOT_FOUND",
            "evidence": f"Verification failed: {exc}",
            "confidence": 0.0
        }

    raw = response.choices[0].message.content.strip()

    verdict = "NOT_FOUND"
    evidence = "none found"
    confidence = 0.5

    for line in raw.split("\n"):
        if line.startswith("VERDICT:"):
            v = line.replace("VERDICT:", "").strip()
            if v in ("SUPPORTED", "CONTRADICTED", "NOT_FOUND"):
                verdict = v
        elif line.startswith("EVIDENCE:"):
            evidence = line.replace("EVIDENCE:", "").strip()
        elif line.startswith("CONFIDENCE:"):
            try:
                confidence = float(line.replace("CONFIDENCE:", "").strip())
            except ValueError:
                confidence = 0.5

    return {
        "claim": claim,
        "verdict": verdict,
        "evidence": evidence,
        "confidence": confidence
    }


def score_answer(answer: str, source_chunks: list[dict], client: OpenAI) -> dict:
    """
    Runs the full hallucination check pipeline on an LLM answer.

    FAITHFULNESS SCORE = supported_claims / total_claims
    Returns per-claim verdicts + score + list of failed claims for reprompt.
    """
    
    # Don't score if the answer is "not found"
    not_found_phrases = ["not found in document", "no information", "cannot find"]
    if len(answer.strip()) < 20 or any(p in answer.lower() for p in not_found_phrases):
        return empty_score("Answer was empty or not found — nothing to verify")
    
    
    print("  Extracting claims from answer...")
    claims = extract_claims(answer, client)
    print(f"  Found {len(claims)} claims to verify")
    if not claims:
        return empty_score("No verifiable claims could be extracted")

    results = []
    for i, claim in enumerate(claims):
        print(f"  Verifying claim {i+1}/{len(claims)}: {claim[:50]}...")
        result = verify_claim(claim, source_chunks, client)
        results.append(result)

    supported    = sum(1 for r in results if r["verdict"] == "SUPPORTED")
    contradicted = sum(1 for r in results if r["verdict"] == "CONTRADICTED")
    not_found    = sum(1 for r in results if r["verdict"] == "NOT_FOUND")
    total        = len(results)

    faithfulness_score = supported / total if total > 0 else 0.0
    failed_claims = [r["claim"] for r in results if r["verdict"] != "SUPPORTED"]

    return {
        "faithfulness_score": round(faithfulness_score, 3),
        "total_claims": total,
        "supported": supported,
        "contradicted": contradicted,
        "not_found": not_found,
        "claim_results": results,
        "failed_claims": failed_claims
    }
