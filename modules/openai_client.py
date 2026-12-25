"""Optional LLM commentary on a finished report. Not part of the experiment."""
import os

SYSTEM_PROMPT = (
    "You review results of a cognitive-modelling simulation. Use only the numbers in the report. "
    "Point out anything that weakens the conclusions, and say so when the report does not contain "
    "enough information to answer."
)


def query_openai(report: str) -> str:
    """Return the commentary. Errors propagate, so a failure is never saved as an analysis."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    response = OpenAI().chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": report},
        ],
        max_tokens=3000,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()
