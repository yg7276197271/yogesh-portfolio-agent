"""The portfolio as an MCP server, so a visitor's own AI assistant can query it directly.
Read-only, public data. Served over streamable HTTP at /mcp."""
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from .tools import (K, analyze_jd, building_blocks_text, career_overview_text, contact_text, format_analysis,
                    lab_overview_text, search_text)

mcp = FastMCP(
    "Yogesh Joshi portfolio",
    instructions=(
        "Public, read-only facts about Yogesh Joshi, a Lead Java Engineer: work history, measured results, skills, "
        "system-design practice. Answer only from these tools; if something is not covered, say so and use get_contact."
    ),
    stateless_http=True,
    json_response=True,
    # Public read-only server behind a hosting proxy: the Host header is the Render hostname, not localhost.
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@mcp.tool()
def get_profile() -> str:
    """Short profile: who Yogesh is, education, certifications, recognition and where he is based."""
    return search_text("Yogesh Joshi profile education certifications recognition", k=1)


@mcp.tool()
def get_experience(company: str = "") -> str:
    """Work history with measured results. Pass a company (Qualys, Citibank, FIS, TCS) for detail, or leave empty for
    a one-line summary of every role."""
    projects = K["PROJECTS"]
    if not company.strip():
        return career_overview_text()
    q = company.strip().lower()
    for key, p in projects.items():
        if q in (key, p["name"].lower()) or q in p["name"].lower() or q in p.get("client", "").lower():
            lines = [f"{p['name']} - {p['role']}, {p['period']}, {p['place']}", p["summary"],
                     f"Stack: {', '.join(p['stack'])}", "Results:"] + [f"- {s}" for s in p["scope"]]
            if p["leadership"]:
                lines += ["Leadership:"] + [f"- {s}" for s in p["leadership"]]
            return "\n".join(lines + [f"Page: #/work/{key}"])
    return f"No employer matching '{company}'. Available: {', '.join(p['name'] for p in projects.values())}."


@mcp.tool()
def search_portfolio(query: str) -> str:
    """Semantic search across work, results, engineering notes, system-design practice and DSA. Returns passages."""
    return search_text(query[:500], k=5)


@mcp.tool()
def match_job(job_description: str) -> str:
    """Compare a job description with Yogesh's documented experience: matched skills with evidence, technologies not
    documented, and years requested. A keyword comparison, not a hiring decision."""
    return format_analysis(analyze_jd(job_description[:6000]))


@mcp.tool()
def get_system_design(name: str = "") -> str:
    """System designs he has practised (learning, not production work). Leave empty to list them, or pass a name such
    as 'whatsapp' or 'ticketmaster' for the key decisions and trade-off."""
    hld = K["HLD"]
    if not name.strip():
        return lab_overview_text()
    q = name.strip().lower()
    for key, d in hld.items():
        if q in (key, d["name"].lower()) or q in d["name"].lower() or q in d["like"].lower():
            decisions = "\n".join(f"- {t}: {b}" for t, b in d["decisions"])
            return f"{d['name']} ({d['like']}). Scale: {d['scale']}\n{d['summary']}\nDecisions:\n{decisions}"
    return f"No design matching '{name}'. Available: {', '.join(d['name'] for d in hld.values())}."


@mcp.tool()
def get_building_blocks() -> str:
    """System-design building blocks he has used in production versus only studied."""
    return building_blocks_text()


@mcp.tool()
def get_contact() -> str:
    """Yogesh's public contact details."""
    return contact_text()
