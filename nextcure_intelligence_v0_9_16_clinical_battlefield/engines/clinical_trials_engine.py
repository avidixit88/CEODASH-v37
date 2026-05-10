"""Live ClinicalTrials.gov intelligence lane.

Phase 1 goal:
- Pull compact live trial signals from ClinicalTrials.gov on each analysis run.
- Score and synthesize them into the four executive buckets.
- Preserve backend hooks so the same structured study records can later be persisted
  into a database without changing the executive UI contract.

This module intentionally avoids a Streamlit cache. While the prototype is on
Streamlit Community Cloud, each run fetches fresh data with small page sizes and
short timeouts, then fails gracefully if the upstream service is unavailable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import json
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from config.clinical_trials_sources import (
    CLINICAL_TRIALS_PAGE_SIZE,
    CLINICAL_TRIALS_TIMEOUT_SECONDS,
    CLINICAL_TRIAL_SEARCH_SPECS,
    ClinicalTrialSearchSpec,
)

API_BASE = "https://clinicaltrials.gov/api/v2/studies"


DIRECT_LANE_ORDER = ["CDH6 / Ovarian ADC", "B7-H4 ADC", "Ovarian ADC"]
SIDE_LANE_ORDER = ["Alzheimer's Side Channel", "Bone Disease Side Channel"]
LANE_DISPLAY = {
    "CDH6 / Ovarian ADC": "CDH6 / ovarian ADC",
    "B7-H4 ADC": "B7-H4 ADC",
    "Ovarian ADC": "ovarian ADC",
    "ADC Oncology": "broader oncology ADC",
    "Alzheimer's Side Channel": "Alzheimer's exploratory area",
    "Bone Disease Side Channel": "bone-disease exploratory area",
}


def _lane_label(lane: str) -> str:
    return LANE_DISPLAY.get(lane, lane.replace(" Side Channel", " exploratory area"))


def _join_labels(lanes: list[str]) -> str:
    labels = [_lane_label(lane) for lane in lanes]
    if not labels:
        return "the monitored clinical landscape"
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + f", and {labels[-1]}"


@dataclass(frozen=True)
class TrialRecord:
    nct_id: str
    title: str
    sponsor: str
    phase: str
    status: str
    conditions: str
    interventions: str
    start_date: str
    last_update: str
    source_query: str
    lane: str
    url: str


@dataclass(frozen=True)
class ClinicalTrialSignal:
    bucket: str
    title: str
    finding: str
    value: str
    evidence: str
    priority: int


@dataclass(frozen=True)
class ClinicalTrialsSummary:
    source_status: str
    fetched_at_utc: str
    total_trials: int
    active_trials: int
    lanes_covered: list[str]
    signals: list[ClinicalTrialSignal]
    trial_table: pd.DataFrame
    persistence_payload: list[dict[str, Any]]
    source_errors: list[str]

    @property
    def new_information(self) -> list[str]:
        return [s.finding for s in self.signals if s.bucket == "new_information"]

    @property
    def value_interpretation(self) -> list[str]:
        return [s.value for s in self.signals if s.bucket == "value"]

    @property
    def trend_inference(self) -> list[str]:
        return [s.finding for s in self.signals if s.bucket == "trend"]

    @property
    def positioning_implications(self) -> list[str]:
        return [s.finding for s in self.signals if s.bucket == "positioning"]


def _extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return ", ".join(_extract_text(v) for v in value if _extract_text(v))
    if isinstance(value, dict):
        return ", ".join(_extract_text(v) for v in value.values() if _extract_text(v))
    return str(value).strip()


def _first_date(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("date") or value.get("startDate") or value.get("completionDate") or "")
    return _extract_text(value)


def _phase(protocol: dict[str, Any]) -> str:
    phases = protocol.get("designModule", {}).get("phases")
    text = _extract_text(phases)
    return text or "Not specified"


def _sponsor(protocol: dict[str, Any]) -> str:
    lead = protocol.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {})
    return _extract_text(lead.get("name")) or "Unknown sponsor"


def _interventions(protocol: dict[str, Any]) -> str:
    arms = protocol.get("armsInterventionsModule", {}).get("interventions", []) or []
    names = []
    for item in arms:
        name = item.get("name") if isinstance(item, dict) else None
        if name:
            names.append(str(name))
    return ", ".join(dict.fromkeys(names)) or "Not specified"


def _conditions(protocol: dict[str, Any]) -> str:
    return _extract_text(protocol.get("conditionsModule", {}).get("conditions")) or "Not specified"


def _status(protocol: dict[str, Any]) -> str:
    return _extract_text(protocol.get("statusModule", {}).get("overallStatus")) or "Unknown"


def _title(protocol: dict[str, Any]) -> str:
    id_module = protocol.get("identificationModule", {})
    return _extract_text(id_module.get("briefTitle") or id_module.get("officialTitle")) or "Untitled trial"


def _nct_id(protocol: dict[str, Any]) -> str:
    return _extract_text(protocol.get("identificationModule", {}).get("nctId"))


def _record_from_study(study: dict[str, Any], spec: ClinicalTrialSearchSpec) -> TrialRecord | None:
    protocol = study.get("protocolSection", {}) if isinstance(study, dict) else {}
    nct_id = _nct_id(protocol)
    if not nct_id:
        return None
    status_module = protocol.get("statusModule", {})
    return TrialRecord(
        nct_id=nct_id,
        title=_title(protocol),
        sponsor=_sponsor(protocol),
        phase=_phase(protocol),
        status=_status(protocol),
        conditions=_conditions(protocol),
        interventions=_interventions(protocol),
        start_date=_first_date(status_module.get("startDateStruct")),
        last_update=_first_date(status_module.get("lastUpdatePostDateStruct")),
        source_query=spec.query,
        lane=spec.label,
        url=f"https://clinicaltrials.gov/study/{nct_id}",
    )


def _request_payload(params: dict[str, str]) -> dict[str, Any]:
    url = f"{API_BASE}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": "NextCure-Intelligence-Prototype/0.9.13"})
    with urlopen(request, timeout=CLINICAL_TRIALS_TIMEOUT_SECONDS) as response:  # noqa: S310 - fixed public API endpoint
        return json.loads(response.read().decode("utf-8"))


def _fetch_spec(spec: ClinicalTrialSearchSpec) -> tuple[list[TrialRecord], str | None]:
    base_params = {
        "query.term": spec.query,
        "pageSize": str(CLINICAL_TRIALS_PAGE_SIZE),
        "format": "json",
    }
    attempts = [
        # Preferred if accepted by the upstream API: newest/most recently updated first.
        base_params | {"sort": "LastUpdatePostDate:desc"},
        # Safe fallback if the API rejects or changes sort syntax.
        base_params,
    ]
    last_error: str | None = None
    payload: dict[str, Any] | None = None
    for params in attempts:
        try:
            payload = _request_payload(params)
            break
        except Exception as exc:  # network/API failure should never break the dashboard
            last_error = f"{type(exc).__name__}: {exc}"

    if payload is None:
        return [], f"{spec.label}: {last_error or 'unknown upstream error'}"

    records: list[TrialRecord] = []
    for study in payload.get("studies", []) or []:
        record = _record_from_study(study, spec)
        if record is not None:
            records.append(record)
    return records, None


def _is_active(status: str) -> bool:
    text = status.lower()
    return any(token in text for token in ["recruiting", "active", "enrolling", "not yet recruiting"])


def _trial_table(records: list[TrialRecord]) -> pd.DataFrame:
    columns = [
        "Lane", "NCT ID", "Sponsor", "Phase", "Status", "Title",
        "Conditions", "Interventions", "Start Date", "Last Update", "URL",
    ]
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([
        {
            "Lane": r.lane,
            "NCT ID": r.nct_id,
            "Sponsor": r.sponsor,
            "Phase": r.phase,
            "Status": r.status,
            "Title": r.title,
            "Conditions": r.conditions,
            "Interventions": r.interventions,
            "Start Date": r.start_date,
            "Last Update": r.last_update,
            "URL": r.url,
        }
        for r in records
    ])


def _summarize_lanes(records: list[TrialRecord]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for r in records:
        lane = summary.setdefault(r.lane, {"count": 0, "active": 0, "sponsors": set(), "phases": set()})
        lane["count"] += 1
        lane["active"] += 1 if _is_active(r.status) else 0
        lane["sponsors"].add(r.sponsor)
        lane["phases"].add(r.phase)
    for lane in summary.values():
        lane["sponsors"] = sorted(lane["sponsors"])
        lane["phases"] = sorted(lane["phases"])
    return summary



def _lane_records(records: list[TrialRecord], lane_name: str) -> list[TrialRecord]:
    return [r for r in records if r.lane == lane_name]


def _active_records(records: list[TrialRecord]) -> list[TrialRecord]:
    return [r for r in records if _is_active(r.status)]


def _sponsor_phrase(records: list[TrialRecord], limit: int = 4) -> str:
    sponsors = []
    for r in records:
        if r.sponsor and r.sponsor != "Unknown sponsor" and r.sponsor not in sponsors:
            sponsors.append(r.sponsor)
    if not sponsors:
        return "sponsor detail not clearly listed"
    if len(sponsors) <= limit:
        return ", ".join(sponsors)
    return ", ".join(sponsors[:limit]) + f", +{len(sponsors) - limit} more"


def _phase_phrase(phases: list[str] | set[str]) -> str:
    clean = [p for p in sorted(phases) if p and p != "Not specified"]
    return ", ".join(clean[:4]) if clean else "phase detail not consistently specified"


def _clinical_activity_phrase(data: dict[str, Any], lane_name: str) -> str:
    active = int(data.get("active", 0) or 0)
    total = int(data.get("count", 0) or 0)
    label = _lane_label(lane_name)
    if total <= 0:
        return f"{label} did not contribute enough usable clinical signal to elevate this run"
    ratio = active / total
    if active >= 6 and ratio >= 0.75:
        return f"{label} is showing broad active clinical presence in this run"
    if active >= 3:
        return f"{label} remains meaningfully active in the current clinical sample"
    if active > 0:
        return f"{label} is present, but the signal is narrower than the larger monitored lanes"
    return f"{label} appeared in the clinical landscape, but active development was limited in this run"


def _phase_stage_phrase(phases: list[str] | set[str]) -> str:
    clean = {str(p).upper().replace(" ", "") for p in phases if p and p != "Not specified"}
    if any("PHASE3" in p for p in clean):
        return "the landscape includes late-stage programs, so the field is no longer purely exploratory"
    if any("PHASE2" in p for p in clean):
        return "mid-stage studies are present, which suggests the space is moving beyond first-in-human exploration"
    if any("PHASE1" in p for p in clean):
        return "the activity is still mostly early-stage, leaving room for differentiated clinical positioning"
    return "phase detail is inconsistent, so maturity should be interpreted cautiously"


def _maturity_label(phases: list[str] | set[str]) -> str:
    clean = {str(p).upper().replace(" ", "") for p in phases if p and p != "Not specified"}
    if any("PHASE3" in p for p in clean):
        return "late-stage anchor present"
    if any("PHASE2" in p for p in clean):
        return "mid-stage validation emerging"
    if any("PHASE1" in p for p in clean):
        return "early clinical field"
    return "maturity unclear"


def _theme_phrase(theme: str) -> str:
    mapping = {
        "biomarker / patient-selection language": "patient-selection / biomarker language",
        "combination strategy": "combination strategy",
        "ovarian / gynecologic focus": "ovarian / gynecologic focus",
        "antibody / ADC modality language": "antibody / ADC modality language",
    }
    return mapping.get(theme, theme)


def _theme_hits(records: list[TrialRecord]) -> dict[str, int]:
    theme_terms = {
        "biomarker / patient-selection language": ["biomarker", "expression", "positive", "selected", "selection", "stratified", "molecular"],
        "combination strategy": ["combination", "combined", "plus", "with pembrolizumab", "with chemotherapy", "with paclitaxel"],
        "ovarian / gynecologic focus": ["ovarian", "fallopian", "peritoneal", "gynecologic", "gynaecologic"],
        "antibody / ADC modality language": ["adc", "antibody drug", "antibody-drug", "antibody", "conjugate"],
    }
    counts = {theme: 0 for theme in theme_terms}
    for r in records:
        haystack = " ".join([r.title, r.conditions, r.interventions]).lower()
        for theme, terms in theme_terms.items():
            if any(term in haystack for term in terms):
                counts[theme] += 1
    return {theme: count for theme, count in counts.items() if count > 0}


def _top_theme_sentence(records: list[TrialRecord], scope: str) -> tuple[str, str] | None:
    hits = _theme_hits(records)
    if not hits:
        return None
    ranked = sorted(hits.items(), key=lambda item: item[1], reverse=True)
    top_theme, _ = ranked[0]
    other = [_theme_phrase(name) for name, _count in ranked[1:3]]
    detail = f"; secondary themes include {', '.join(other)}" if other else ""
    return (
        f"Across {scope}, the strongest repeated trial-design language is {_theme_phrase(top_theme)}{detail}.",
        "This matters because repeated protocol language reveals what sponsors are choosing to emphasize clinically, which is more useful than simply knowing that studies exist.",
    )


def _fragmentation_read(records: list[TrialRecord], lane_names: list[str]) -> str:
    lane_count = len(lane_names)
    sponsor_count = len({r.sponsor for r in records if r.sponsor and r.sponsor != "Unknown sponsor"})
    phases = {r.phase for r in records if r.phase and r.phase != "Not specified"}
    maturity = _phase_stage_phrase(phases)
    if sponsor_count >= 5 and lane_count >= 2:
        return (
            f"The direct oncology battlefield is active but fragmented across multiple sponsors; {maturity}. "
            "That is not automatically good or bad. The edge is to make the CDH6 / ovarian ADC story sharper than the category itself: why this target, why this patient population, and why the approach can stand out inside a crowded ADC conversation."
        )
    if sponsor_count >= 2:
        return (
            f"The direct oncology battlefield has multiple active sponsors but is not overwhelmingly broad in this sample; {maturity}. "
            "The edge is focus: use the clinical landscape to show that the category is alive while keeping the differentiation narrative specific to NextCure's own program rather than generic ADC momentum."
        )
    return (
        f"The direct oncology signal is present but narrow in this run; {maturity}. "
        "The edge is selectivity: avoid overstating category heat and instead emphasize the most defensible clinical angle supported by NextCure's own data and upcoming catalysts."
    )


def _latest_update_sentence(records: list[TrialRecord]) -> str | None:
    latest = sorted(_active_records(records), key=lambda r: r.last_update or "", reverse=True)[:3]
    if not latest:
        return None
    pieces = []
    for r in latest:
        phase = f", {r.phase}" if r.phase and r.phase != "Not specified" else ""
        pieces.append(f"{r.sponsor} ({_lane_label(r.lane)}{phase})")
    return "Recent updates worth noticing: " + "; ".join(pieces) + "."


def _build_signals(records: list[TrialRecord], errors: list[str]) -> list[ClinicalTrialSignal]:
    signals: list[ClinicalTrialSignal] = []
    if not records:
        detail = "ClinicalTrials.gov did not provide enough usable signal to support a clinical-landscape conclusion in this run."
        if errors:
            detail += " Source diagnostics were captured without interrupting the dashboard."
        return [
            ClinicalTrialSignal(
                bucket="new_information",
                title="ClinicalTrials.gov source status",
                finding=detail,
                value="This is a source-health read, not an investment conclusion. It keeps the executive workflow stable when the upstream API is unavailable.",
                evidence="Source diagnostics were captured below the Executive Summary when available.",
                priority=99,
            )
        ]

    lane_summary = _summarize_lanes(records)
    top_lanes = sorted(lane_summary.items(), key=lambda item: (item[1]["active"], item[1]["count"]), reverse=True)
    direct_lane_names = [name for name in DIRECT_LANE_ORDER if name in lane_summary]
    side_lane_names = [name for name in SIDE_LANE_ORDER if name in lane_summary]
    direct_records = [r for r in records if r.lane in direct_lane_names]
    ovarian_records = [r for r in records if r.lane in {"Ovarian ADC", "CDH6 / Ovarian ADC"}]
    b7h4_records = _lane_records(records, "B7-H4 ADC")
    side_records = [r for r in records if r.lane in side_lane_names]

    if direct_lane_names:
        strongest_direct = sorted(
            ((lane, lane_summary[lane]) for lane in direct_lane_names),
            key=lambda item: (item[1]["active"], item[1]["count"]),
            reverse=True,
        )[0]
        lane_name, data = strongest_direct
        lane_recs = _lane_records(records, lane_name)
        signals.append(ClinicalTrialSignal(
            bucket="new_information",
            title="Clinical battlefield read",
            finding=(
                f"The clearest directly relevant clinical signal is {_lane_label(lane_name)}. "
                f"{_clinical_activity_phrase(data, lane_name)}, with representative sponsors including {_sponsor_phrase(lane_recs)}. "
                f"The broader monitored direct set includes {_join_labels(direct_lane_names)}, so the oncology read is specific rather than a generic ADC headline."
            ),
            value=(
                "This matters because it shows where the live clinical battlefield is actually moving. The useful read is not that studies exist; it is which named target/indication areas are active enough to shape investor expectations."
            ),
            evidence=f"Maturity read for {_lane_label(lane_name)}: {_maturity_label(data['phases'])}.",
            priority=1,
        ))
    else:
        leader, data = top_lanes[0]
        signals.append(ClinicalTrialSignal(
            bucket="new_information",
            title="Clinical battlefield read",
            finding=(
                "The current live pull did not elevate a strong CDH6, B7-H4, or ovarian ADC signal. "
                f"The strongest activity instead came from {_lane_label(leader)}, which should be treated as contextual intelligence rather than core pipeline read-through."
            ),
            value="This prevents the executive summary from forcing a pipeline-specific conclusion when the clinical source does not support one.",
            evidence=f"Representative sponsors: {_sponsor_phrase(_lane_records(records, leader))}.",
            priority=1,
        ))

    recent = _latest_update_sentence(records)
    if recent:
        signals.append(ClinicalTrialSignal(
            bucket="new_information",
            title="Recently updated clinical movement",
            finding=recent,
            value="Recent updates help distinguish live sponsor movement from stale listings, but they should be interpreted through target relevance rather than treated as automatic competitive threats.",
            evidence="; ".join(f"{r.nct_id}: {r.title}" for r in sorted(_active_records(records), key=lambda r: r.last_update or "", reverse=True)[:3]),
            priority=2,
        ))

    if direct_lane_names:
        signals.append(ClinicalTrialSignal(
            bucket="value",
            title="Where the edge may be",
            finding=_fragmentation_read(direct_records, direct_lane_names),
            value=(
                "Dense clinical activity is not automatically positive. It can validate the field, but it also raises the bar for differentiation. The executive edge is identifying where NextCure can sound more precise than the broader ADC category: target rationale, patient selection, clinical timing, and evidence quality."
            ),
            evidence=f"Direct oncology sponsors surfaced: {_sponsor_phrase(direct_records, limit=7)}.",
            priority=3,
        ))

    theme_sentence = _top_theme_sentence(direct_records or records, "the directly relevant oncology records" if direct_records else "the monitored clinical records")
    if theme_sentence:
        finding, value = theme_sentence
        signals.append(ClinicalTrialSignal(
            bucket="value",
            title="Protocol-language signal",
            finding=finding,
            value=value,
            evidence="Theme scan is based on trial titles, conditions, and listed interventions from the live pull.",
            priority=4,
        ))

    if direct_lane_names:
        direct_parts = []
        for lane in direct_lane_names:
            data = lane_summary[lane]
            direct_parts.append(f"{_lane_label(lane)}: {_maturity_label(data['phases'])}")
        signals.append(ClinicalTrialSignal(
            bucket="trend",
            title="Maturity map",
            finding=(
                "ClinicalTrials.gov is showing a mixed-maturity battlefield, not one simple category trend. "
                + "; ".join(direct_parts) + "."
            ),
            value=(
                "This is the strategic read: if the field is active but unevenly mature, a company can still create advantage by owning a clearer clinical narrative rather than merely claiming category exposure."
            ),
            evidence="Phase tags are taken directly from the current ClinicalTrials.gov records.",
            priority=5,
        ))

    if ovarian_records:
        ovarian_sponsors = _sponsor_phrase(ovarian_records, limit=5)
        signals.append(ClinicalTrialSignal(
            bucket="trend",
            title="Ovarian ADC terrain",
            finding=(
                f"Ovarian ADC remains the most strategically relevant terrain for this dashboard. The live pull points to an active but sponsor-fragmented landscape, with {ovarian_sponsors} among the names surfaced."
            ),
            value=(
                "The strategic edge may be that much of the ovarian ADC landscape still appears fragmented and early-to-mid stage rather than dominated by a small number of entrenched winners. That creates room for a sharper CDH6 narrative if the company can clearly articulate why its biological rationale, patient-selection logic, or future catalyst path is more differentiated than the broader ovarian ADC conversation."
            ),
            evidence=f"Observed ovarian-linked maturity: {_phase_stage_phrase({r.phase for r in ovarian_records})}.",
            priority=6,
        ))

    if b7h4_records:
        signals.append(ClinicalTrialSignal(
            bucket="trend",
            title="B7-H4 read-through",
            finding=(
                f"B7-H4 remains a target-adjacent comparator, not the same story as CDH6. The live records surfaced { _sponsor_phrase(b7h4_records, limit=4) }, which helps track whether investor attention is drifting toward neighboring gynecologic-oncology targets."
            ),
            value=(
                "B7-H4 momentum matters because investors often group adjacent gynecologic-oncology ADC stories together before separating winners from the broader field. If B7-H4 attention continues strengthening, it can indirectly raise investor sensitivity to differentiated ovarian oncology narratives, including CDH6."
            ),
            evidence=f"B7-H4 maturity read: {_phase_stage_phrase({r.phase for r in b7h4_records})}.",
            priority=7,
        ))

    if side_records:
        side_rank = sorted(
            ((lane, lane_summary[lane]) for lane in side_lane_names if lane in lane_summary),
            key=lambda item: (item[1]["active"], item[1]["count"]),
            reverse=True,
        )
        if side_rank:
            lane, data = side_rank[0]
            signals.append(ClinicalTrialSignal(
                bucket="trend",
                title="Exploratory area filter",
                finding=(
                    f"Among exploratory areas, {_lane_label(lane)} showed the strongest live clinical activity. This should be treated as optionality intelligence, not as the core oncology investment thesis."
                ),
                value=(
                    "The edge is discipline: side-channel activity can reveal future partnering or platform-extension angles, but it should not dilute the main CDH6 / ovarian ADC positioning until stronger strategic linkage appears."
                ),
                evidence=f"Representative sponsors: {', '.join(data['sponsors'][:4]) or 'N/A'}.",
                priority=8,
            ))

    if direct_lane_names:
        signals.append(ClinicalTrialSignal(
            bucket="positioning",
            title="NXTC positioning implication",
            finding=(
                "NXTC should be evaluated against an active and specific clinical battlefield, not a dormant category and not generic small-cap biotech. "
                "The near-term positioning edge is likely not claiming generic ADC exposure, but framing CDH6 as a more targeted ovarian-oncology story inside a field that still appears fragmented and competitively unsettled."
            ),
            value=(
                "If NXTC's stock is not receiving credit while related clinical lanes remain active, the practical question becomes: what evidence, catalyst framing, or communication would make the market see the program as differentiated rather than simply another ADC participant?"
            ),
            evidence="ClinicalTrials.gov records are kept below the Executive Summary as supporting evidence.",
            priority=9,
        ))
    else:
        signals.append(ClinicalTrialSignal(
            bucket="positioning",
            title="NXTC positioning implication",
            finding="The live clinical pull did not support a strong direct clinical read-through, so NXTC positioning should lean more heavily on market behavior, peer performance, and company-specific catalysts in this run.",
            value="This keeps the system from overstating clinical-trial relevance when the live records do not support it.",
            evidence="ClinicalTrials.gov records are kept below the Executive Summary as supporting evidence.",
            priority=9,
        ))

    return sorted(signals, key=lambda s: s.priority)


def build_clinical_trials_intelligence() -> ClinicalTrialsSummary:
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    by_nct: dict[str, TrialRecord] = {}
    errors: list[str] = []

    for spec in CLINICAL_TRIAL_SEARCH_SPECS:
        records, error = _fetch_spec(spec)
        if error:
            errors.append(error)
        for record in records:
            existing = by_nct.get(record.nct_id)
            # Keep the highest-priority/source-specific lane for duplicates.
            if existing is None:
                by_nct[record.nct_id] = record
            else:
                existing_priority = next((s.priority for s in CLINICAL_TRIAL_SEARCH_SPECS if s.label == existing.lane), 99)
                if spec.priority < existing_priority:
                    by_nct[record.nct_id] = record

    records = list(by_nct.values())
    records.sort(key=lambda r: (r.last_update or "", r.nct_id), reverse=True)
    signals = _build_signals(records, errors)
    table = _trial_table(records)
    payload = [asdict(record) | {"fetched_at_utc": fetched_at, "source": "clinicaltrials.gov"} for record in records]
    active_count = sum(1 for r in records if _is_active(r.status))
    source_status = "live" if records else ("degraded" if errors else "empty")

    return ClinicalTrialsSummary(
        source_status=source_status,
        fetched_at_utc=fetched_at,
        total_trials=len(records),
        active_trials=active_count,
        lanes_covered=sorted({r.lane for r in records}),
        signals=signals,
        trial_table=table,
        persistence_payload=payload,
        source_errors=errors,
    )
