"""Tools the agent can call. All of them are read-only and use public portfolio data."""
import re
from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings

from .knowledge import load

INDEX_DIR = Path(__file__).parent / "data" / "faiss_index"
K = load()


@lru_cache(maxsize=1)
def _store() -> FAISS:
    return FAISS.load_local(
        str(INDEX_DIR), OpenAIEmbeddings(model="text-embedding-3-small"), allow_dangerous_deserialization=True
    )  # the index is built by us from public data, never from user input


@tool
def search_portfolio(query: str) -> str:
    """Search Yogesh's published portfolio: work history, projects, measured results, engineering notes,
    system-design practice, DSA and skills. Use this for ANY question about his experience. Returns passages
    with a source link; cite the link as a markdown link."""
    hits = _store().similarity_search(query, k=7)
    return "\n\n".join(f"[{d.metadata['title']}]({d.metadata['link']})\n{d.page_content}" for d in hits)


def _find_terms(text: str, terms) -> list[str]:
    return [t for t in terms if re.search(rf"(^|[^a-z]){re.escape(t)}([^a-z]|$)", text)]


@tool
def match_job_description(job_description: str) -> str:
    """Compare a pasted job description with Yogesh's documented experience. Returns the skills that match
    (with the projects that prove them), technologies that are not documented, and the years requested.
    Use this whenever the visitor pastes a job description or asks if he fits a role."""
    t = job_description.lower()[:6000]
    evidence = K["SKILL_EVIDENCE"]
    hits = [s for s in _find_terms(t, evidence) if not (s == "spring" and "spring boot" in t)]
    gaps = _find_terms(t, K["OTHER_TECH"])
    years = re.search(r"(\d+)\s*\+?\s*years", t)

    def label(s):
        return K["SKILL_LABEL"].get(s) or s.title()

    def proof(key):
        if key == "lab":
            return "[the lab](#/lab)"
        if key.startswith("lab:"):
            k = key[4:]
            return f"[{K['HLD'][k]['name']} design](#/lab/{k})"
        return f"[{K['PROJECTS'][key]['name']}](#/work/{key})"

    lines = ["MATCHED (documented in his experience):"]
    lines += [f"- {label(s)}: " + (", ".join(proof(p) for p in evidence[s]) or "listed in skills") for s in hits] or ["- none recognised"]
    lines.append("NOT DOCUMENTED (worth a conversation): " + (", ".join(label(g) for g in gaps) or "none found"))
    if years:
        lines.append(f"Role asks for {years.group(1)}+ years; Yogesh has 11+.")
    lines.append("Keyword comparison only; seniority, depth and domain fit need a human conversation.")
    return "\n".join(lines)


@tool
def get_contact_details() -> str:
    """Return Yogesh's public contact details. Use when the visitor wants to reach him, hire him or schedule a chat."""
    p = K["PROFILE"]
    return f"Email: {p['email']}\nLinkedIn: {p['linkedin']}"


TOOLS = [search_portfolio, match_job_description, get_contact_details]
