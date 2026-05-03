from __future__ import annotations

import hashlib
import html
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv

try:
    from parallel import Parallel
except Exception:  # pragma: no cover - handled at runtime for demo mode
    Parallel = None  # type: ignore[assignment]


load_dotenv()

APP_TITLE = "Thesis Radar"
DEFAULT_THESIS = "Find startups building AI agents for healthcare operations"
EXPORT_DIR = Path("exports")
EXPORT_DIR.mkdir(exist_ok=True)


SAMPLE_MARKET_MAP: dict[str, Any] = {
    "companies": [
        {
            "name": "CareOps Copilot",
            "website": "https://example.com/careops",
            "segment": "Patient access",
            "funding_signal": "Seed-stage signal from product launch coverage",
            "hiring_signal": "Hiring for implementation and integrations roles",
            "traction_signal": "Claims workflow pilots with regional clinics",
            "why_matches": "Automates intake, prior auth prep, and scheduling follow-up for operations teams.",
            "evidence_urls": ["https://example.com/careops-launch"],
            "confidence": 0.78,
            "rank_score": 91,
            "recruit_fit": "Strong fit if you want agent orchestration, evals, and healthcare workflow depth.",
        },
        {
            "name": "NurseDesk AI",
            "website": "https://example.com/nursedesk",
            "segment": "Clinical operations",
            "funding_signal": "Accelerator and early customer announcements",
            "hiring_signal": "Backend and platform roles mention EHR integrations",
            "traction_signal": "Pilot references across care coordination teams",
            "why_matches": "Turns inbound care-team requests into routed, audited task plans.",
            "evidence_urls": ["https://example.com/nursedesk-care"],
            "confidence": 0.74,
            "rank_score": 86,
            "recruit_fit": "Good fit for systems design, workflow automation, and human-in-the-loop UX.",
        },
        {
            "name": "ClaimPilot",
            "website": "https://example.com/claimpilot",
            "segment": "Revenue cycle",
            "funding_signal": "Recent partnership and sales hiring signals",
            "hiring_signal": "Hiring for ML infra, data extraction, and deployment engineers",
            "traction_signal": "Public case studies around denial prevention",
            "why_matches": "Uses agents to monitor claims, draft appeals, and surface missing documentation.",
            "evidence_urls": ["https://example.com/claimpilot-case-study"],
            "confidence": 0.81,
            "rank_score": 88,
            "recruit_fit": "Great fit if you can talk about reliability, citations, and operational guardrails.",
        },
        {
            "name": "ClinicFlow",
            "website": "https://example.com/clinicflow",
            "segment": "Practice automation",
            "funding_signal": "Bootstrapped growth signals from customer count mentions",
            "hiring_signal": "Open roles emphasize full-stack product velocity",
            "traction_signal": "Targets independent clinics with admin workload reduction",
            "why_matches": "Coordinates reminders, referrals, paperwork, and billing handoffs from one agent workspace.",
            "evidence_urls": ["https://example.com/clinicflow-customers"],
            "confidence": 0.69,
            "rank_score": 79,
            "recruit_fit": "Useful target for a product-minded engineer who can ship polished operator tools.",
        },
        {
            "name": "OpsScribe Health",
            "website": "https://example.com/opsscribe",
            "segment": "Documentation ops",
            "funding_signal": "Enterprise sales motion with payer/provider references",
            "hiring_signal": "Hiring for security, compliance, and workflow engineers",
            "traction_signal": "Mentioned in procurement and vendor pages",
            "why_matches": "Summarizes operational conversations and creates follow-up tasks with source links.",
            "evidence_urls": ["https://example.com/opsscribe-security"],
            "confidence": 0.72,
            "rank_score": 82,
            "recruit_fit": "Good fit if your story includes trusted AI, audit trails, and B2B integrations.",
        },
    ],
    "clusters": [
        {"segment": "Patient access", "count": 1, "market_gap": "Eligibility checks and referrals still look fragmented."},
        {"segment": "Clinical operations", "count": 1, "market_gap": "Care-team inbox automation has strong workflow pain."},
        {"segment": "Revenue cycle", "count": 1, "market_gap": "Denials and prior auth remain clear budget owners."},
        {"segment": "Practice automation", "count": 1, "market_gap": "SMB clinics want lower setup cost and simpler UX."},
        {"segment": "Documentation ops", "count": 1, "market_gap": "Trust, auditability, and compliance are differentiators."},
    ],
    "brief": (
        "Demo mode market map. The strongest wedge is revenue cycle and prior authorization because the buyer, ROI, "
        "and workflow pain are easy to explain. The best recruiting angle is to show you can build cited AI systems "
        "that operators can trust, not just natural-language search."
    ),
    "mode": "demo",
}


OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "json",
    "json_schema": {
        "type": "object",
        "properties": {
            "companies": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "website": {"type": "string"},
                        "segment": {"type": "string"},
                        "funding_signal": {"type": "string"},
                        "hiring_signal": {"type": "string"},
                        "traction_signal": {"type": "string"},
                        "why_matches": {"type": "string"},
                        "evidence_urls": {"type": "array", "items": {"type": "string"}},
                        "confidence": {"type": "number"},
                        "rank_score": {"type": "number"},
                        "recruit_fit": {"type": "string"},
                    },
                    "required": [
                        "name",
                        "website",
                        "segment",
                        "funding_signal",
                        "hiring_signal",
                        "traction_signal",
                        "why_matches",
                        "evidence_urls",
                        "confidence",
                        "rank_score",
                        "recruit_fit",
                    ],
                },
            },
            "clusters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "segment": {"type": "string"},
                        "count": {"type": "number"},
                        "market_gap": {"type": "string"},
                    },
                    "required": ["segment", "count", "market_gap"],
                },
            },
            "brief": {"type": "string"},
        },
        "required": ["companies", "clusters", "brief"],
    },
}


DEPTH_TO_PROCESSOR = {
    "Fast": "base",
    "Standard": "core",
    "Deep": "pro",
}

DEEP_RESEARCH_PROCESSORS = {
    "Fast": "pro-fast",
    "Standard": "pro",
    "Deep": "ultra-fast",
}

MAX_EXCERPTS_PER_SOURCE = 1
MAX_TITLE_CHARS = 140
MAX_EXCERPT_CHARS = 420

SOURCE_BUDGETS: dict[str, dict[str, int]] = {
    "Lean": {
        "source_limit": 5,
        "batch_size": 5,
        "excerpt_chars": 420,
        "max_batches": 1,
    },
    "Balanced": {
        "source_limit": 12,
        "batch_size": 4,
        "excerpt_chars": 320,
        "max_batches": 3,
    },
    "Broad": {
        "source_limit": 20,
        "batch_size": 5,
        "excerpt_chars": 220,
        "max_batches": 4,
    },
}


def _empty_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "Rank",
            "Company",
            "Segment",
            "Score",
            "Confidence",
            "Website",
            "Why it matches",
            "Hiring signal",
            "Recruiter fit",
        ]
    )


def _empty_plot() -> Any:
    fig = px.scatter(
        pd.DataFrame({"Score": [], "Confidence": [], "Company": [], "Segment": []}),
        x="Score",
        y="Confidence",
        hover_name="Company",
        color="Segment",
    )
    fig.update_layout(
        height=340,
        margin={"l": 16, "r": 16, "t": 30, "b": 16},
        xaxis_range=[0, 100],
        yaxis_range=[0, 1],
        template="plotly_white",
    )
    return fig


def _progress_html(percent: int, label: str) -> str:
    percent = max(0, min(100, int(percent)))
    safe_label = html.escape(label)
    return f"""
<div class="progress-wrap" aria-label="{safe_label}">
  <div class="progress-meta">
    <span>{safe_label}</span>
    <span>{percent}%</span>
  </div>
  <div class="progress-track">
    <div class="progress-fill" style="width: {percent}%"></div>
  </div>
</div>
"""


def _event_dict(event: Any) -> dict[str, Any]:
    if hasattr(event, "model_dump"):
        return event.model_dump()
    if hasattr(event, "dict"):
        return event.dict()
    return getattr(event, "__dict__", {})


def _event_message(event: Any) -> str:
    data = _event_dict(event)
    message = data.get("message")
    if message:
        return _truncate_text(message, 140)
    source_stats = data.get("source_stats") or {}
    read_count = source_stats.get("num_sources_read")
    considered_count = source_stats.get("num_sources_considered")
    if read_count is not None or considered_count is not None:
        return f"Read {read_count or 0} sources; considered {considered_count or 0}."
    run = data.get("run") or {}
    status = run.get("status")
    if status:
        return f"Run status: {status}."
    return "Working..."


def _event_progress(event: Any, base: int, span: int) -> int:
    data = _event_dict(event)
    progress_meter = data.get("progress_meter")
    if isinstance(progress_meter, (int, float)):
        return base + int((max(0, min(100, progress_meter)) / 100) * span)
    return base


def _completed_event_output(event: Any) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    data = _event_dict(event)
    if data.get("type") != "task_run.state":
        return None, {}
    run = data.get("run") or {}
    status = run.get("status")
    if status == "failed":
        error = run.get("error") or {}
        raise RuntimeError(error.get("message") or str(error) or "Parallel task failed.")
    if status != "completed":
        return None, {}
    output = data.get("output")
    if not output:
        return None, {}
    raw = _task_output_content(output)
    basis = _serialize_basis({"output": output})
    return raw, basis


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {"brief": value}
        except json.JSONDecodeError:
            return {"brief": value}
    return {"brief": str(value)}


def _task_output_content(result: Any) -> dict[str, Any]:
    raw = _safe_json(getattr(result, "output", result))
    content = raw.get("content")
    if isinstance(content, dict):
        return content
    output = raw.get("output")
    if isinstance(output, dict) and isinstance(output.get("content"), dict):
        return output["content"]
    return raw


def _truncate_text(value: Any, max_chars: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _compact_excerpts(
    excerpts: Any,
    max_chars: int = MAX_EXCERPT_CHARS,
    max_items: int = MAX_EXCERPTS_PER_SOURCE,
) -> list[str]:
    if excerpts is None:
        return []
    if isinstance(excerpts, list):
        items = excerpts[:max_items]
    else:
        items = [excerpts]
    return [_truncate_text(item, max_chars) for item in items if item]


def _source_budget_config(source_budget: str) -> dict[str, int]:
    return SOURCE_BUDGETS.get(source_budget, SOURCE_BUDGETS["Lean"])


def _chunked(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _company_key(company: dict[str, Any]) -> str:
    website = str(company.get("website") or "").lower().strip()
    if website:
        website = website.replace("https://", "").replace("http://", "")
        website = website.replace("www.", "").split("/")[0]
        if website:
            return website
    name = str(company.get("name") or "").lower()
    return "".join(character for character in name if character.isalnum())


def _merge_company(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    if incoming.get("rank_score", 0) > existing.get("rank_score", 0):
        merged.update(incoming)

    evidence_urls = []
    for url in existing.get("evidence_urls", []) + incoming.get("evidence_urls", []):
        if url and url not in evidence_urls:
            evidence_urls.append(url)
    merged["evidence_urls"] = evidence_urls
    merged["confidence"] = round(max(existing.get("confidence", 0), incoming.get("confidence", 0)), 2)
    merged["rank_score"] = round(max(existing.get("rank_score", 0), incoming.get("rank_score", 0)), 1)
    return merged


def _serialize_basis(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    if hasattr(result, "model_dump"):
        raw = result.model_dump()
    elif hasattr(result, "dict"):
        raw = result.dict()
    else:
        raw = getattr(result, "__dict__", {})
    basis = raw.get("basis") or raw.get("output", {}).get("basis")
    return basis or {}


def _normalize_market_map(
    raw: dict[str, Any],
    thesis: str,
    max_companies: int,
    mode: str,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    companies = raw.get("companies") or []
    normalized_companies: list[dict[str, Any]] = []

    for index, company in enumerate(companies[:max_companies], start=1):
        if not isinstance(company, dict):
            continue
        confidence = max(0.0, min(1.0, _safe_float(company.get("confidence"), 0.5)))
        score = max(0.0, min(100.0, _safe_float(company.get("rank_score"), 70.0)))
        urls = company.get("evidence_urls") or []
        if isinstance(urls, str):
            urls = [urls]
        normalized_companies.append(
            {
                "rank": index,
                "name": str(company.get("name") or "Unknown company"),
                "website": str(company.get("website") or ""),
                "segment": str(company.get("segment") or "Uncategorized"),
                "funding_signal": str(company.get("funding_signal") or "No signal found"),
                "hiring_signal": str(company.get("hiring_signal") or "No signal found"),
                "traction_signal": str(company.get("traction_signal") or "No signal found"),
                "why_matches": str(company.get("why_matches") or "Relevant to the thesis."),
                "evidence_urls": [str(url) for url in urls if url],
                "confidence": round(confidence, 2),
                "rank_score": round(score, 1),
                "recruit_fit": str(company.get("recruit_fit") or "Potential fit worth inspecting."),
            }
        )

    if not normalized_companies and allow_fallback:
        fallback = SAMPLE_MARKET_MAP["companies"][:max_companies]
        normalized_companies = [
            {**company, "rank": index}
            for index, company in enumerate(fallback, start=1)
        ]
        mode = "demo"

    if not normalized_companies:
        return {
            "companies": [],
            "clusters": [],
            "brief": f"No companies were found for thesis '{thesis}'. Try Broad source budget or a more specific thesis.",
            "mode": mode,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "thesis": thesis,
        }

    clusters = raw.get("clusters") or []
    if not isinstance(clusters, list) or not clusters:
        segment_counts = pd.DataFrame(normalized_companies)["segment"].value_counts().to_dict()
        clusters = [
            {"segment": segment, "count": count, "market_gap": "Inspect buyer pain and workflow urgency."}
            for segment, count in segment_counts.items()
        ]

    brief = str(raw.get("brief") or "")
    if not brief:
        top = normalized_companies[0]["name"]
        brief = (
            f"For thesis '{thesis}', start with {top}. The top-ranked companies combine clear workflow pain, "
            "visible hiring or traction signals, and a credible wedge for agentic automation."
        )

    return {
        "companies": sorted(normalized_companies, key=lambda item: item["rank_score"], reverse=True),
        "clusters": clusters,
        "brief": brief,
        "mode": mode,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "thesis": thesis,
    }


def _merge_market_maps(
    market_maps: list[dict[str, Any]],
    thesis: str,
    max_companies: int,
    source_budget: str,
    source_count: int,
    batch_count: int,
) -> dict[str, Any]:
    companies_by_key: dict[str, dict[str, Any]] = {}
    for market_map in market_maps:
        for company in market_map.get("companies", []):
            key = _company_key(company)
            if not key:
                continue
            if key in companies_by_key:
                companies_by_key[key] = _merge_company(companies_by_key[key], company)
            else:
                companies_by_key[key] = dict(company)

    companies = sorted(companies_by_key.values(), key=lambda item: item.get("rank_score", 0), reverse=True)[:max_companies]
    for index, company in enumerate(companies, start=1):
        company["rank"] = index

    if companies:
        segment_counts = pd.DataFrame(companies)["segment"].value_counts().to_dict()
        clusters = [
            {
                "segment": segment,
                "count": count,
                "market_gap": "Review the strongest companies and evidence URLs in this segment.",
            }
            for segment, count in segment_counts.items()
        ]
    else:
        clusters = []

    return {
        "companies": companies,
        "clusters": clusters,
        "brief": (
            f"Looped over {source_count} Search sources using {batch_count} Task batch"
            f"{'' if batch_count == 1 else 'es'} in {source_budget} mode. "
            "The table merges duplicate company mentions, keeps the strongest evidence, and ranks the best targets."
        ),
        "mode": "live-loop",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "thesis": thesis,
    }


def _market_map_to_dataframe(market_map: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for index, company in enumerate(market_map.get("companies", []), start=1):
        company["rank"] = index
        rows.append(
            {
                "Rank": index,
                "Company": company["name"],
                "Segment": company["segment"],
                "Score": company["rank_score"],
                "Confidence": company["confidence"],
                "Website": company["website"],
                "Why it matches": company["why_matches"],
                "Hiring signal": company["hiring_signal"],
                "Recruiter fit": company["recruit_fit"],
            }
        )
    return pd.DataFrame(rows)


def _market_map_to_plot(market_map: dict[str, Any]) -> Any:
    df = _market_map_to_dataframe(market_map)
    if df.empty:
        return _empty_plot()
    fig = px.scatter(
        df,
        x="Score",
        y="Confidence",
        color="Segment",
        size="Score",
        hover_name="Company",
        hover_data=["Hiring signal"],
    )
    fig.update_traces(marker={"sizemin": 8, "line": {"width": 1, "color": "#1f2937"}})
    fig.update_layout(
        height=340,
        margin={"l": 16, "r": 16, "t": 30, "b": 16},
        xaxis_range=[0, 100],
        yaxis_range=[0, 1],
        template="plotly_white",
        legend_title_text="Segment",
    )
    return fig


def _company_detail(name: str | None, market_map: dict[str, Any] | None) -> str:
    if not name or not market_map:
        return "Select a company after building a market map."
    company = next((item for item in market_map.get("companies", []) if item["name"] == name), None)
    if not company:
        return "Select a company after building a market map."

    evidence = "\n".join(f"- [{url}]({url})" for url in company.get("evidence_urls", [])) or "- No evidence URL returned."
    return f"""### {company["name"]}

**Segment:** {company["segment"]}

**Why it matches:** {company["why_matches"]}

**Funding signal:** {company["funding_signal"]}

**Traction signal:** {company["traction_signal"]}

**Hiring signal:** {company["hiring_signal"]}

**Recruiter fit:** {company["recruit_fit"]}

**Evidence**
{evidence}
"""


def _evidence_json(market_map: dict[str, Any], basis: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "mode": market_map.get("mode"),
        "generated_at": market_map.get("generated_at"),
        "clusters": market_map.get("clusters", []),
        "company_evidence": [
            {
                "company": company["name"],
                "confidence": company["confidence"],
                "urls": company.get("evidence_urls", []),
            }
            for company in market_map.get("companies", [])
        ],
        "parallel_basis": basis or {},
    }


def _recruiter_markdown(market_map: dict[str, Any]) -> str:
    companies = market_map.get("companies", [])
    if not companies:
        return "Build a market map to generate the recruiter view."

    top_lines = "\n".join(
        f"{index}. **{company['name']}** - {company['recruit_fit']}"
        for index, company in enumerate(companies[:5], start=1)
    )
    return f"""## Recruiter View

**Thesis:** {market_map.get("thesis", DEFAULT_THESIS)}

**Best targets**
{top_lines}

**Pitch angle**
{market_map.get("brief")}

**Interview story to tell**
I built this as an agentic research cockpit: Parallel handles fresh web research and cited structured extraction, while the app turns that into a decision workflow with ranking, evidence, export, and recruiter-specific interpretation.
"""


def _write_export(market_map: dict[str, Any]) -> str:
    df = _market_map_to_dataframe(market_map)
    digest = hashlib.sha1((market_map.get("thesis", "") + market_map.get("generated_at", "")).encode()).hexdigest()[:8]
    csv_path = EXPORT_DIR / f"thesis-radar-{digest}.csv"
    df.to_csv(csv_path, index=False)

    report_path = EXPORT_DIR / f"thesis-radar-{digest}.md"
    lines = [
        f"# Thesis Radar: {market_map.get('thesis', DEFAULT_THESIS)}",
        "",
        market_map.get("brief", ""),
        "",
        "## Companies",
    ]
    for company in market_map.get("companies", []):
        lines.extend(
            [
                "",
                f"### {company['rank']}. {company['name']}",
                f"- Segment: {company['segment']}",
                f"- Score: {company['rank_score']}",
                f"- Confidence: {company['confidence']}",
                f"- Why it matches: {company['why_matches']}",
                f"- Hiring signal: {company['hiring_signal']}",
                f"- Recruiter fit: {company['recruit_fit']}",
                f"- Website: {company['website']}",
            ]
        )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return str(report_path)


class ParallelMarketResearch:
    def __init__(self) -> None:
        self.api_key = os.getenv("PARALLEL_API_KEY", "")
        self.force_demo = os.getenv("THESIS_RADAR_FORCE_DEMO", "").lower() in {"1", "true", "yes"}
        self.client = Parallel(api_key=self.api_key) if Parallel and self.api_key and not self.force_demo else None

    @property
    def available(self) -> bool:
        return self.client is not None

    def run(
        self,
        thesis: str,
        depth: str,
        max_companies: int,
        source_budget: str = "Lean",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.available:
            time.sleep(0.6)
            raw = {
                **SAMPLE_MARKET_MAP,
                "brief": (
                    SAMPLE_MARKET_MAP["brief"]
                    + " Add PARALLEL_API_KEY to .env to switch this from demo data to live cited research."
                ),
            }
            return _normalize_market_map(raw, thesis, max_companies, "demo"), {"source_budget": source_budget}

        search_context = self.discover_sources(thesis, source_budget)
        return self.run_with_sources(thesis, depth, max_companies, source_budget, search_context)

    def run_deep_research(
        self,
        thesis: str,
        depth: str,
        max_companies: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.available:
            time.sleep(0.6)
            raw = {
                **SAMPLE_MARKET_MAP,
                "brief": (
                    SAMPLE_MARKET_MAP["brief"]
                    + " Add PARALLEL_API_KEY to .env to run Parallel Deep Research."
                ),
            }
            return _normalize_market_map(raw, thesis, max_companies, "demo"), {
                "research_engine": "Deep Research",
                "processor": DEEP_RESEARCH_PROCESSORS.get(depth, "pro"),
            }

        processor = DEEP_RESEARCH_PROCESSORS.get(depth, "pro")
        prompt = self._deep_research_prompt(thesis, max_companies)
        run = self.client.task_run.create(
            input=prompt,
            processor=processor,
            task_spec={"output_schema": OUTPUT_SCHEMA},
        )
        result = self.client.task_run.result(run.run_id, api_timeout=3600)
        raw = _task_output_content(result)
        market_map = _normalize_market_map(raw, thesis, max_companies, "deep-research", allow_fallback=False)
        basis = {
            "research_engine": "Deep Research",
            "processor": processor,
            "run_id": getattr(run, "run_id", None),
            "parallel_basis": _serialize_basis(result),
        }
        return market_map, basis

    def run_with_sources(
        self,
        thesis: str,
        depth: str,
        max_companies: int,
        source_budget: str,
        search_context: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        config = _source_budget_config(source_budget)
        batches = _chunked(search_context, config["batch_size"])[: config["max_batches"]]
        if not batches:
            batches = [[]]

        batch_maps = []
        batch_basis = []
        for batch_index, batch in enumerate(batches, start=1):
            raw, basis = self._run_task_batch(
                thesis=thesis,
                depth=depth,
                max_companies=max_companies,
                source_notes=batch,
                batch_index=batch_index,
                batch_count=len(batches),
            )
            batch_maps.append(
                _normalize_market_map(raw, thesis, max_companies * 2, "live-batch", allow_fallback=False)
            )
            batch_basis.append(
                {
                    "batch": batch_index,
                    "source_count": len(batch),
                    "basis": basis,
                }
            )

        market_map = _merge_market_maps(
            batch_maps,
            thesis=thesis,
            max_companies=max_companies,
            source_budget=source_budget,
            source_count=len(search_context),
            batch_count=len(batches),
        )
        basis = {
            "source_budget": source_budget,
            "search_source_count": len(search_context),
            "task_batch_count": len(batches),
            "source_notes": search_context,
            "batch_basis": batch_basis,
        }
        return market_map, basis

    def _run_task_batch(
        self,
        thesis: str,
        depth: str,
        max_companies: int,
        source_notes: list[dict[str, Any]],
        batch_index: int,
        batch_count: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        run = self.create_task_batch(thesis, depth, max_companies, source_notes, batch_index, batch_count)
        result = self.client.task_run.result(run.run_id, api_timeout=1800)
        raw = _task_output_content(result)
        return raw, _serialize_basis(result)

    def create_task_batch(
        self,
        thesis: str,
        depth: str,
        max_companies: int,
        source_notes: list[dict[str, Any]],
        batch_index: int,
        batch_count: int,
    ) -> Any:
        task_input = {
            "thesis": thesis,
            "source_notes": source_notes,
            "instruction": (
                f"Batch {batch_index} of {batch_count}. Find up to {max_companies} credible companies that match the thesis. "
                "Prefer current primary sources, company pages, funding announcements, hiring pages, and customer evidence. "
                "Do not invent companies or facts. Return only companies with evidence URLs."
            ),
        }
        run = self.client.task_run.create(
            input=task_input,
            processor=DEPTH_TO_PROCESSOR.get(depth, "core"),
            task_spec={"output_schema": OUTPUT_SCHEMA},
            enable_events=True,
        )
        return run

    def create_deep_research_run(self, thesis: str, depth: str, max_companies: int) -> Any:
        processor = DEEP_RESEARCH_PROCESSORS.get(depth, "pro")
        prompt = self._deep_research_prompt(thesis, max_companies)
        return self.client.task_run.create(
            input=prompt,
            processor=processor,
            task_spec={"output_schema": OUTPUT_SCHEMA},
            enable_events=True,
        )

    def _deep_research_prompt(self, thesis: str, max_companies: int) -> str:
        return f"""Create a cited market map for this thesis:

{thesis}

Research current public web sources broadly. Find up to {max_companies} credible companies that match the thesis.

Prioritize:
- company/product pages
- funding announcements
- customer case studies
- hiring pages or job posts
- reputable news, investor, accelerator, and ecosystem sources

For each company, determine:
- company name and website
- market segment
- funding signal
- hiring signal
- traction signal
- why it matches the thesis
- evidence URLs
- confidence from 0 to 1
- rank score from 0 to 100
- recruiter fit: why this company would be interesting for an engineer building agentic research systems

Do not invent companies or facts. Prefer primary sources. If evidence is weak, lower the confidence.
"""

    def discover_sources(self, thesis: str, source_budget: str) -> list[dict[str, Any]]:
        config = _source_budget_config(source_budget)
        objective = (
            "Find current sources that identify companies, hiring signals, funding signals, "
            f"customer traction, and product positioning for this market thesis: {thesis}"
        )
        queries = [
            thesis,
            f"{thesis} startups funding hiring customers",
            f"{thesis} product launch case study",
        ]
        try:
            search = self.client.search(objective=objective, search_queries=queries, mode="basic")
        except Exception:
            search = self.client.search(objective=objective, search_queries=queries)

        results = []
        seen_urls = set()
        for result in getattr(search, "results", []):
            if len(results) >= config["source_limit"]:
                break
            if hasattr(result, "model_dump"):
                result = result.model_dump()
            elif hasattr(result, "dict"):
                result = result.dict()
            else:
                result = getattr(result, "__dict__", result)
            if isinstance(result, dict):
                url = result.get("url")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                results.append(
                    {
                        "title": _truncate_text(result.get("title"), MAX_TITLE_CHARS),
                        "url": url,
                        "publish_date": result.get("publish_date"),
                        "excerpts": _compact_excerpts(result.get("excerpts"), config["excerpt_chars"]),
                    }
                )
        return results


def build_market_map(
    thesis: str,
    depth: str,
    max_companies: int,
    source_budget: str,
    research_engine: str,
) -> Any:
    thesis = (thesis or DEFAULT_THESIS).strip()
    client = ParallelMarketResearch()

    empty = _empty_dataframe()
    plot = _empty_plot()
    empty_picker = gr.update(choices=[], value=None)

    def payload(
        status_text: str,
        progress_percent: int,
        progress_label: str,
        table_value: pd.DataFrame | None = None,
        plot_value: Any | None = None,
        evidence_value: dict[str, Any] | None = None,
        recruiter_value: str = "Preparing recruiter view...",
        export_value: str | None = None,
        picker_value: Any = None,
        detail_value: str = "Select a company after building a market map.",
        state_value: dict[str, Any] | None = None,
    ) -> tuple[Any, ...]:
        return (
            status_text,
            _progress_html(progress_percent, progress_label),
            table_value if table_value is not None else empty,
            plot_value if plot_value is not None else plot,
            evidence_value or {},
            recruiter_value,
            export_value,
            picker_value if picker_value is not None else empty_picker,
            detail_value,
            state_value or {},
        )

    status = "Starting research run..."
    yield payload(status, 5, "Starting")

    if client.available:
        if research_engine == "Deep Research":
            status = (
                "Live mode: using Parallel Deep Research with the "
                f"{DEEP_RESEARCH_PROCESSORS.get(depth, 'pro')} processor."
            )
        else:
            status = (
                "Live mode: using Parallel Search plus Task loop with the "
                f"{DEPTH_TO_PROCESSOR.get(depth, 'core')} processor."
            )
    else:
        status = "Demo mode: no PARALLEL_API_KEY found, so the app is showing the complete product flow with sample data."
    yield payload(status, 12, "Selected engine")

    try:
        if client.available and research_engine == "Deep Research":
            processor = DEEP_RESEARCH_PROCESSORS.get(depth, "pro")
            run = client.create_deep_research_run(thesis, depth, int(max_companies))
            yield payload(
                f"Running Parallel Deep Research with {processor}. Run ID: {run.run_id}",
                30,
                "Deep research running",
            )
            raw = None
            event_basis = {}
            for event in client.client.task_run.events(run.run_id):
                maybe_raw, maybe_basis = _completed_event_output(event)
                yield payload(
                    f"Deep Research: {_event_message(event)}",
                    _event_progress(event, 30, 50),
                    "Deep research running",
                )
                if maybe_raw is not None:
                    raw = maybe_raw
                    event_basis = maybe_basis
                    break
            if raw is None:
                result = client.client.task_run.result(run.run_id, api_timeout=3600)
                raw = _task_output_content(result)
                event_basis = _serialize_basis(result)
            market_map = _normalize_market_map(raw, thesis, int(max_companies), "deep-research", allow_fallback=False)
            basis = {
                "research_engine": "Deep Research",
                "processor": processor,
                "run_id": run.run_id,
                "parallel_basis": event_basis,
            }
        elif client.available:
            yield payload(f"Searching broadly with {source_budget} source budget...", 25, "Searching sources")
            source_notes = client.discover_sources(thesis, source_budget)
            config = _source_budget_config(source_budget)
            batches = _chunked(source_notes, config["batch_size"])[: config["max_batches"]]
            if not batches:
                batches = [[]]
            batch_count = len(batches)
            yield payload(
                f"Found {len(source_notes)} unique sources. Running {batch_count} compact Task batch"
                f"{'' if batch_count == 1 else 'es'}...",
                55,
                "Task batches running",
            )
            batch_maps = []
            batch_basis = []
            market_map = _merge_market_maps([], thesis, int(max_companies), source_budget, len(source_notes), batch_count)
            basis = {
                "source_budget": source_budget,
                "search_source_count": len(source_notes),
                "task_batch_count": batch_count,
                "source_notes": source_notes,
                "batch_basis": batch_basis,
            }
            progress_start = 35
            progress_span = 45
            for batch_index, batch in enumerate(batches, start=1):
                batch_base = progress_start + int(((batch_index - 1) / batch_count) * progress_span)
                batch_span = max(8, int(progress_span / batch_count))
                run = client.create_task_batch(
                    thesis=thesis,
                    depth=depth,
                    max_companies=int(max_companies),
                    source_notes=batch,
                    batch_index=batch_index,
                    batch_count=batch_count,
                )
                yield payload(
                    f"Batch {batch_index}/{batch_count} started. Run ID: {run.run_id}",
                    batch_base,
                    f"Batch {batch_index}/{batch_count}",
                    table_value=_market_map_to_dataframe(market_map),
                    plot_value=_market_map_to_plot(market_map),
                    evidence_value=_evidence_json(market_map, basis),
                )
                raw = None
                event_basis = {}
                for event in client.client.task_run.events(run.run_id):
                    maybe_raw, maybe_basis = _completed_event_output(event)
                    yield payload(
                        f"Batch {batch_index}/{batch_count}: {_event_message(event)}",
                        _event_progress(event, batch_base, batch_span),
                        f"Batch {batch_index}/{batch_count}",
                        table_value=_market_map_to_dataframe(market_map),
                        plot_value=_market_map_to_plot(market_map),
                        evidence_value=_evidence_json(market_map, basis),
                    )
                    if maybe_raw is not None:
                        raw = maybe_raw
                        event_basis = maybe_basis
                        break
                if raw is None:
                    result = client.client.task_run.result(run.run_id, api_timeout=1800)
                    raw = _task_output_content(result)
                    event_basis = _serialize_basis(result)
                batch_maps.append(
                    _normalize_market_map(raw, thesis, int(max_companies) * 2, "live-batch", allow_fallback=False)
                )
                batch_basis.append(
                    {
                        "batch": batch_index,
                        "source_count": len(batch),
                        "run_id": run.run_id,
                        "basis": event_basis,
                    }
                )
                market_map = _merge_market_maps(
                    batch_maps,
                    thesis=thesis,
                    max_companies=int(max_companies),
                    source_budget=source_budget,
                    source_count=len(source_notes),
                    batch_count=batch_count,
                )
                basis = {
                    "source_budget": source_budget,
                    "search_source_count": len(source_notes),
                    "task_batch_count": batch_count,
                    "source_notes": source_notes,
                    "batch_basis": batch_basis,
                }
                yield payload(
                    f"Batch {batch_index}/{batch_count} complete. Merged {len(market_map.get('companies', []))} companies so far.",
                    min(82, batch_base + batch_span),
                    f"Batch {batch_index}/{batch_count} complete",
                    table_value=_market_map_to_dataframe(market_map),
                    plot_value=_market_map_to_plot(market_map),
                    evidence_value=_evidence_json(market_map, basis),
                    recruiter_value=_recruiter_markdown(market_map),
                    picker_value=gr.update(
                        choices=[company["name"] for company in market_map.get("companies", [])],
                        value=(market_map.get("companies", [{}])[0].get("name") if market_map.get("companies") else None),
                    ),
                    detail_value=_company_detail(
                        market_map.get("companies", [{}])[0].get("name") if market_map.get("companies") else None,
                        market_map,
                    ),
                    state_value=market_map,
                )
        else:
            yield payload("Simulating discovery and enrichment stages...", 40, "Demo run")
            if research_engine == "Deep Research":
                market_map, basis = client.run_deep_research(thesis, depth, int(max_companies))
            else:
                market_map, basis = client.run(thesis, depth, int(max_companies), source_budget)

        yield payload("Rendering market map...", 85, "Rendering outputs")
        df = _market_map_to_dataframe(market_map)
        plot = _market_map_to_plot(market_map)
        evidence = _evidence_json(market_map, basis)
        recruiter = _recruiter_markdown(market_map)
        export_path = _write_export(market_map)
        names = [company["name"] for company in market_map.get("companies", [])]
        first = names[0] if names else None
        detail = _company_detail(first, market_map)
        final_status = (
            f"Done. Built {len(names)} ranked targets in {market_map.get('mode')} mode at "
            f"{market_map.get('generated_at')}."
        )
        yield payload(
            final_status,
            100,
            "Complete",
            table_value=df,
            plot_value=plot,
            evidence_value=evidence,
            recruiter_value=recruiter,
            export_value=export_path,
            picker_value=gr.update(choices=names, value=first),
            detail_value=detail,
            state_value=market_map,
        )
    except Exception as exc:
        message = f"Research run failed: {exc}"
        fallback = _normalize_market_map(SAMPLE_MARKET_MAP, thesis, int(max_companies), "demo")
        df = _market_map_to_dataframe(fallback)
        plot = _market_map_to_plot(fallback)
        evidence = _evidence_json(fallback, {"error": str(exc)})
        recruiter = _recruiter_markdown(fallback)
        export_path = _write_export(fallback)
        names = [company["name"] for company in fallback.get("companies", [])]
        first = names[0] if names else None
        yield payload(
            message,
            100,
            "Finished with fallback",
            table_value=df,
            plot_value=plot,
            evidence_value=evidence,
            recruiter_value=recruiter,
            export_value=export_path,
            picker_value=gr.update(choices=names, value=first),
            detail_value=_company_detail(first, fallback),
            state_value=fallback,
        )


def select_company(name: str, market_map: dict[str, Any]) -> str:
    return _company_detail(name, market_map)


CSS = """
:root {
  --radius-lg: 8px;
}

body {
  background: #f8fafc;
}

.gradio-container {
  max-width: 1280px !important;
}

#hero {
  padding: 10px 0 6px;
}

#hero h1 {
  font-size: 32px;
  line-height: 1.08;
  margin-bottom: 6px;
}

#hero p {
  color: #475569;
  font-size: 15px;
  margin: 0;
}

.panel {
  border: 1px solid #e2e8f0;
  border-radius: var(--radius-lg);
  background: #ffffff;
}

button.primary {
  border-radius: 6px !important;
}

.control-guide {
  color: #64748b;
  font-size: 13px;
  line-height: 1.35;
  margin: -2px 0 4px;
}

.control-guide strong {
  color: #334155;
  font-weight: 650;
}

.build-button {
  padding-top: 24px;
}

.progress-wrap {
  margin: 4px 0 12px;
}

.progress-meta {
  display: flex;
  justify-content: space-between;
  color: #475569;
  font-size: 13px;
  margin-bottom: 6px;
}

.progress-track {
  height: 8px;
  overflow: hidden;
  border-radius: 999px;
  background: #e2e8f0;
}

.progress-fill {
  height: 100%;
  border-radius: inherit;
  background: linear-gradient(90deg, #3b82f6, #14b8a6);
  transition: width 240ms ease;
}
"""


with gr.Blocks(title=APP_TITLE) as demo:
    market_state = gr.State({})

    gr.Markdown(
        f"""
<div id="hero">
  <h1>{APP_TITLE}</h1>
  <p>An agentic market-mapping cockpit powered by Parallel Search and Task research.</p>
</div>
"""
    )

    thesis_input = gr.Textbox(
        label="Market thesis",
        value=DEFAULT_THESIS,
        lines=2,
        max_lines=4,
        placeholder="Find companies doing X for Y buyer...",
    )

    gr.Markdown(
        """
<div class="control-guide">
  <strong>Engine</strong>: loop shows orchestration, Deep Research runs Parallel's multi-step researcher.
  <strong>Depth</strong>: processor strength.
  <strong>Budget</strong>: Search sources for loop mode.
  <strong>Max</strong>: final companies shown.
</div>
"""
    )

    with gr.Row():
        with gr.Column(scale=3, min_width=390):
            research_engine_input = gr.Radio(
                ["Search + Task Loop", "Deep Research"],
                value="Search + Task Loop",
                label="Research engine",
            )
        with gr.Column(scale=2, min_width=270):
            depth_input = gr.Radio(
                ["Fast", "Standard", "Deep"],
                value="Standard",
                label="Depth",
            )
        with gr.Column(scale=2, min_width=300):
            source_budget_input = gr.Radio(
                ["Lean", "Balanced", "Broad"],
                value="Lean",
                label="Source budget",
            )
        with gr.Column(scale=2, min_width=260):
            max_companies_input = gr.Slider(
                3,
                12,
                value=6,
                step=1,
                label="Max companies",
            )
        with gr.Column(scale=2, min_width=240, elem_classes=["build-button"]):
            run_button = gr.Button("Build Market Map", variant="primary")

    status_output = gr.Markdown("Ready.")
    progress_output = gr.HTML(value=_progress_html(0, "Idle"))

    with gr.Tab("Market Map"):
        map_table = gr.Dataframe(
            value=_empty_dataframe(),
            label="Ranked company targets",
            interactive=False,
            wrap=True,
            show_row_numbers=False,
        )
        map_plot = gr.Plot(value=_empty_plot(), label="Score vs confidence")

    with gr.Tab("Company Detail"):
        company_picker = gr.Dropdown(label="Company", choices=[], interactive=True)
        company_detail = gr.Markdown("Select a company after building a market map.")

    with gr.Tab("Evidence"):
        evidence_output = gr.JSON(label="Citations, basis, and evidence")

    with gr.Tab("Recruiter View"):
        recruiter_output = gr.Markdown("Build a market map to generate the recruiter view.")

    with gr.Tab("Export"):
        export_output = gr.File(label="Markdown report")

    run_button.click(
        fn=build_market_map,
        inputs=[thesis_input, depth_input, max_companies_input, source_budget_input, research_engine_input],
        outputs=[
            status_output,
            progress_output,
            map_table,
            map_plot,
            evidence_output,
            recruiter_output,
            export_output,
            company_picker,
            company_detail,
            market_state,
        ],
    )

    company_picker.change(fn=select_company, inputs=[company_picker, market_state], outputs=company_detail)


if __name__ == "__main__":
    demo.queue(status_update_rate="auto", max_size=12).launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        css=CSS,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
    )
