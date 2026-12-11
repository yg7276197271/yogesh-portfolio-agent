"""Shared portfolio lookups plus the tools the agent can call. All read-only, public data only."""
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


def search_text(query: str, k: int = 7) -> str:
    """Top passages for a query, each headed by a markdown link to its page on the site."""
    hits = _store().similarity_search(query, k=k)
    return "\n\n".join(f"[{d.metadata['title']}]({d.metadata['link']})\n{d.page_content}" for d in hits)


def _find_terms(text: str, terms) -> list[str]:
    return [t for t in terms if re.search(rf"(^|[^a-z]){re.escape(t)}([^a-z]|$)", text)]


def _label(skill: str) -> str:
    return K["SKILL_LABEL"].get(skill) or skill.title()


def _proof(key: str) -> dict:
    if key == "lab":
        return {"label": "The lab", "link": "#/lab"}
    if key.startswith("lab:"):
        k = key[4:]
        return {"label": f"{K['HLD'][k]['name']} design", "link": f"#/lab/{k}"}
    return {"label": K["PROJECTS"][key]["name"], "link": f"#/work/{key}"}


def analyze_jd(job_description: str) -> dict:
    """Deterministic keyword comparison: which skills are evidenced, which technologies are not documented."""
    t = job_description.lower()[:6000]
    evidence = K["SKILL_EVIDENCE"]
    hits = [s for s in _find_terms(t, evidence) if not (s == "spring" and "spring boot" in t)]
    years = re.search(r"(\d+)\s*\+?\s*years", t)
    return {
        "matched": [{"skill": _label(s), "evidence": [_proof(p) for p in evidence[s]]} for s in hits],
        "gaps": [_label(g) for g in _find_terms(t, K["OTHER_TECH"])],
        "years_requested": int(years.group(1)) if years else None,
    }


def format_analysis(a: dict) -> str:
    lines = ["MATCHED (documented in his experience):"]
    lines += [
        f"- {m['skill']}: " + (", ".join(f"[{e['label']}]({e['link']})" for e in m["evidence"]) or "listed in skills")
        for m in a["matched"]
    ] or ["- none recognised"]
    lines.append("NOT DOCUMENTED (worth a conversation): " + (", ".join(a["gaps"]) or "none found"))
    if a["years_requested"]:
        lines.append(f"Role asks for {a['years_requested']}+ years; Yogesh has 11+.")
    lines.append("Keyword comparison only; seniority, depth and domain fit need a human conversation.")
    return "\n".join(lines)


def contact_text() -> str:
    p = K["PROFILE"]
    return f"Email: {p['email']}\nLinkedIn: {p['linkedin']}"


@tool
def search_portfolio(query: str) -> str:
    """Search Yogesh's published portfolio: work history, projects, measured results, engineering notes,
    system-design practice, DSA and skills. Use this for ANY question about his experience. Returns passages
    with a source link; cite the link as a markdown link."""
    return search_text(query)


def career_overview_text() -> str:
    """Every role, newest first, so broad questions never depend on search ranking."""
    lines = []
    for key, p in K["PROJECTS"].items():  # the site lists them newest first
        client = f" ({p['client']})" if p.get("client") else ""
        now = " [CURRENT ROLE]" if p.get("current") else ""
        wins = "; ".join(f"{a} {b}" for a, b in p["wins"])
        lines.append(f"- [{p['name']}{client}](#/work/{key}){now}: {p['role']}, {p['period']}. {p['summary']} Highlights: {wins}.")
    return "Career, newest first:\n" + "\n".join(lines)


def lab_overview_text() -> str:
    """The Lab with explicit depth labels, so 'have you designed / used X?' never depends on search ranking."""
    hld = K["HLD"]
    deep = [(k, d) for k, d in hld.items() if d.get("depth") == "deep"]
    notes = [d["name"] for d in hld.values() if d.get("depth") != "deep"]
    return (
        "DEEP-DIVE DESIGNS (he can defend these end to end; the page has the diagram and trade-offs): "
        + ", ".join(f"[{d['name']}](#/lab/{k})" for k, d in deep)
        + "\nSTUDY-NOTE DESIGNS (worked through at summary level; practice only, no mastery claim): "
        + ", ".join(notes)
        + "\nLOW-LEVEL DESIGN: he wrote his own " + "; ".join(n for n, _ in K["OWN_CODE"])
        + f". He also practised {len(K['LLD'])} LLD problems ({', '.join(n for n, _ in K['LLD'])}) and {len(K['PATTERNS'])} design patterns, as study notes."
        + "\nA design not named above is NOT in his portfolio: say so plainly and say he works through new problems live "
        "with a fixed method based on Hello Interview's Delivery Framework (requirements, core entities, API, "
        "high-level design, then deep dives and trade-offs; he estimates scale only when it changes the design). Do not write out a design for him and do not describe a design's internals beyond its page."
    )


def building_blocks_text() -> str:
    prod = [b["n"] for b in K["BLOCKS"] if b["t"] == "prod"]
    study = [b["n"] for b in K["BLOCKS"] if b["t"] == "study"]
    return (
        "BUILDING BLOCKS HE HAS USED IN PRODUCTION WORK: " + ", ".join(prod)
        + "\nBUILDING BLOCKS STUDIED ONLY (not used in production): " + ", ".join(study)
        + "\nThis list is about his work experience, not about the contents of any design in the lab."
    )


@tool
def get_lab_overview() -> str:
    """The Lab's designs: which ones he can defend end to end, which are study notes, his low-level design work, and
    his design METHOD (the exact steps), and what to say about a design that is not in the portfolio. Use for 'have you
    designed X', 'system design', 'LLD', 'what do you practise', 'what is your approach or method for a new design
    problem' and 'can you defend your Y design'."""
    return lab_overview_text()


@tool
def get_building_blocks() -> str:
    """Which system-design building blocks (caching, rate limiting, consistency, sharding, queues and so on) he has
    used in production versus only studied. Use for 'have you used X in production' or 'do you know X'."""
    return building_blocks_text()


@tool
def get_career_overview() -> str:
    """List ALL of Yogesh's employers and roles, newest first, with dates, summary and headline results. Use this for
    broad questions such as 'tell me his experience', 'career summary', 'where has he worked' or 'who is he'."""
    return career_overview_text()


@tool
def match_job_description(job_description: str) -> str:
    """Compare a pasted job description with Yogesh's documented experience. Returns the skills that match
    (with the projects that prove them), technologies that are not documented, and the years requested.
    Use this whenever the visitor pastes a job description or asks if he fits a role."""
    return format_analysis(analyze_jd(job_description))


@tool
def get_contact_details() -> str:
    """Return Yogesh's public contact details. Use when the visitor wants to reach him, hire him or schedule a chat."""
    return contact_text()


TOOLS = [get_career_overview, get_lab_overview, get_building_blocks, search_portfolio, match_job_description, get_contact_details]
