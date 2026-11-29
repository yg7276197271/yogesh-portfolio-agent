"""Small structured-output steps that run after the main answer: follow-up chips and the spotlight project."""
import os
import re

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .tools import K

_llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.4, max_tokens=160)


class Followups(BaseModel):
    questions: list[str] = Field(description="Up to 3 short questions the visitor might ask next.")


_followups = _llm.with_structured_output(Followups)
_PROJECT_LINK = re.compile(r"#/work/(" + "|".join(map(re.escape, K["PROJECTS"])) + r")\b")


def spotlight_from(answer: str) -> str | None:
    """The first project the answer links to. Deterministic, so the side panel never shows something unrelated."""
    m = _PROJECT_LINK.search(answer)
    return m.group(1) if m else None


async def suggest_followups(question: str, answer: str, persona: str) -> list[str]:
    prompt = (
        "A visitor is exploring Yogesh Joshi's engineering portfolio (work history, measured results, skills, "
        "system-design practice, DSA, how to contact him).\n"
        f"Visitor type: {persona}.\nVisitor asked: {question[:300]}\nAnswer given: {answer[:900]}\n\n"
        "Suggest 3 short follow-up questions (under 70 characters each) the portfolio could answer. "
        "Do not repeat the question just asked."
    )
    try:
        result = await _followups.ainvoke(prompt)
    except Exception as exc:  # chips are a nicety: never fail the answer over them
        print("followups error:", type(exc).__name__)
        return []
    seen, out = {question.strip().lower()}, []
    for q in result.questions:
        q = q.strip()
        if 5 < len(q) <= 90 and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out[:3]
