"""Turns the portfolio data (extracted from index.html) into searchable text chunks."""
import json
from pathlib import Path

from langchain_core.documents import Document

DATA = Path(__file__).parent / "data" / "knowledge.json"


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def _bullets(items) -> str:
    return "\n".join(f"- {i}" for i in items)


def build_documents(k: dict | None = None) -> list[Document]:
    k = k or load()
    docs: list[Document] = []

    def add(text: str, source: str, link: str, title: str):
        docs.append(Document(page_content=text.strip(), metadata={"source": source, "link": link, "title": title}))

    add(
        "Yogesh Joshi is a Lead Java Engineer with 11+ years building distributed, Kafka-driven fintech and "
        "security platforms. Education: BE Computer Engineering, PIIT Navi Mumbai (2014). Certifications: OCPJP 17, "
        "CKAD, AWS Developer Associate, AZ-900, SAFe. Recognition: Star Performer FIS 2023, Employee of the Month FIS 2022. "
        "Languages: English (fluent), German (A1, learning). Based in Pune, India.",
        "profile", "#/journey", "Profile and education",
    )

    for key, p in k["PROJECTS"].items():
        client = f" ({p['client']})" if p.get("client") else ""
        add(
            f"{p['name']}{client} - {p['role']}, {p['period']}, {p['place']}. Domain: {p['domain']}.\n"
            f"{p['summary']}\nStack: {', '.join(p['stack'])}.\nContribution: {p['contribution']}\n"
            + "\n".join(p["overview"]),
            f"work:{key}", f"#/work/{key}", f"{p['name']} overview",
        )
        add(
            f"{p['name']} - what was built and measured results:\n{_bullets(p['scope'])}\n"
            + (f"Leadership at {p['name']}:\n{_bullets(p['leadership'])}\n" if p["leadership"] else "")
            + "Headline numbers: " + "; ".join(f"{a} {b}" for a, b in p["wins"]),
            f"work:{key}", f"#/work/{key}", f"{p['name']} results",
        )

    for n in k["NOTES"]:
        add(f"Engineering note: {n['title']}. {n['body']} Takeaway: {n['takeaway']}",
            f"note:{n['id']}", "#/notes", n["title"])

    for key, d in k["HLD"].items():
        decisions = "\n".join(f"- {t}: {b}" for t, b in d["decisions"])
        trade = f"\nTrade-off - {d['tradeoff'][0]}: {d['tradeoff'][1]}" if d.get("tradeoff") else ""
        depth = (
            "Depth: DEEP DIVE. He can defend this design end to end."
            if d.get("depth") == "deep"
            else "Depth: study note at summary level (practice only). Do not present it as a design he has deeply mastered."
        )
        add(
            f"System design practised: {d['name']} ({d['like']}). {depth} Scale: {d['scale']}. {d['summary']}\n"
            f"Key tech: {', '.join(d['tags'])}.\nDesign decisions:\n{decisions}{trade}",
            f"lab:{key}", f"#/lab/{key}", f"{d['name']} system design",
        )

    prod = [b for b in k["BLOCKS"] if b["t"] == "prod"]
    study = [b for b in k["BLOCKS"] if b["t"] == "study"]
    add(
        "System-design building blocks. USED IN PRODUCTION WORK:\n"
        + "\n".join(f"- {b['n']}: {b['e']} {b['r']}" for b in prod)
        + "\nSTUDIED ONLY (not used in production; say so if asked):\n"
        + "\n".join(f"- {b['n']}" for b in study)
        + "\nAny unfamiliar design question breaks into these blocks; he walks through requirements, core entities, "
        "API, high-level design, then deep dives and trade-offs (Hello Interview's Delivery Framework; he estimates "
        "scale only when it changes the design). For rate limiting and consistency, "
        "specifics are not published: say he has used them in production and suggest asking him directly.",
        "lab:blocks", "#/lab", "Building blocks",
    )

    studied = "\n".join(f"- {area}: {', '.join(topics)}" for area, topics in k["STUDIED"])
    add(
        "Learning and practice outside work (a study lab, not production experience).\n"
        f"Topics studied:\n{studied}\n"
        f"Design patterns: {', '.join(k['PATTERNS'])}.\n"
        f"Low-level design practised: {', '.join(f'{a} ({b})' for a, b in k['LLD'])}.\n"
        f"Own code: {'; '.join(f'{a} - {b}' for a, b in k['OWN_CODE'])}.",
        "lab:study", "#/lab", "Study lab",
    )

    dsa = k["DSA"]
    add(
        f"Data structures and algorithms practice: {dsa['solved']} problems solved in Java. Topics: {', '.join(dsa['topics'])}.\n"
        + "\n".join(f"- {a}: {b}" for a, b in dsa["breakdown"]),
        "lab:dsa", "#/lab", "DSA practice",
    )
    return docs
