"""
MODULE 4: ANSWER GENERATION
============================
Takes the fused context and generates answers using OpenAI.
Three separate calls — one per RAG mode — so the UI can show
all three answers side by side for comparison.
"""

from openai import OpenAI


SYSTEM_PROMPT = """You are a financial analyst assistant.
Answer questions based ONLY on the provided document context.
If the information is not in the context, say "Not found in document."
Be precise with numbers — do not round or approximate figures."""


def generate_answer(question: str, context: str,
                    client: OpenAI,
                    mode: str = "fusion") -> str:
    """
    Generates an answer from the LLM given a question and context.

    mode is just a label ("vector", "graph", "fusion") — it doesn't
    change the generation logic, but it's useful for logging/display.
    """
    prompt = f"""Context from document:
{context}

Question: {question}

Answer based only on the context above:"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=600,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ]
        )
    except Exception as exc:
        return f"Generation failed for {mode} RAG: {exc}"

    return response.choices[0].message.content.strip()
