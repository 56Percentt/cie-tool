"""Matching steps shared by the command-line pipeline and the Streamlit app."""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional

from .matching import MatchConfig, classify_status, match_reason, score_candidates
from .wikidata_client import WikidataClient


_GEO_TOKENS = {
    "afghanistan","albania","algeria","angola","argentina","armenia","australia","austria","azerbaijan",
    "bahrain","bangladesh","belarus","belgium","bolivia","brazil","bulgaria","cambodia","cameroon","canada",
    "chile","china","colombia","croatia","cuba","cyprus","czech","denmark","dominican","ecuador","egypt",
    "ethiopia","finland","france","gabon","georgia","germany","ghana","greece","guatemala","haiti","honduras",
    "hong","kong","hungary","iceland","india","indonesia","iran","iraq","ireland","israel","italy","jamaica",
    "japan","jordan","kazakhstan","kenya","kuwait","kyrgyzstan","laos","latvia","lebanon","libya","lithuania",
    "luxembourg","macedonia","madagascar","malaysia","maldives","mali","malta","mexico","moldova","mongolia",
    "morocco","mozambique","myanmar","namibia","nepal","netherlands","new","zealand","nicaragua","niger","nigeria",
    "norway","oman","pakistan","panama","paraguay","peru","philippines","poland","portugal","qatar","romania",
    "russia","rwanda","saudi","arabia","senegal","serbia","singapore","slovakia","slovenia","somalia","south",
    "africa","spain","sri","lanka","sudan","sweden","switzerland","syria","taiwan","tajikistan","tanzania",
    "thailand","tunisia","turkey","uganda","ukraine","united","arab","emirates","uae","united","kingdom","uk",
    "united","states","usa","uruguay","uzbekistan","venezuela","vietnam","yemen","zambia","zimbabwe",
}

def _fallback_name_queries(normalized_name: str, original_name: str) -> list[str]:
    q = (normalized_name or "").strip()
    orig = (original_name or "").strip()
    out: list[str] = []
    if orig and orig.lower() != q.lower():
        out.append(orig)

    tokens = [t for t in q.split() if t]
    if len(tokens) >= 3:
        out.append(" ".join(tokens[:-1]))

    if tokens:
        trimmed = tokens[:]
        while trimmed and trimmed[-1] in _GEO_TOKENS:
            trimmed = trimmed[:-1]
        no_geo = " ".join(trimmed).strip()
        if no_geo and no_geo.lower() != q.lower():
            out.append(no_geo)
        if no_geo and not no_geo.lower().startswith("the "):
            out.append("the " + no_geo)

    if q and not q.lower().startswith("the "):
        out.append("the " + q)

    seen = set()
    uniq: list[str] = []
    for s in out:
        s2 = (s or "").strip()
        if not s2:
            continue
        key = s2.lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(s2)
        if len(uniq) >= 4:
            break
    return uniq


_ORG_POS_HINTS = (
    "company", "corporation", "multinational", "public company", "private company",
    "bank", "airline", "telecommunications", "telecom", "insurance", "financial",
    "retailer", "manufacturer", "manufacturing", "holding company", "enterprise",
    "organization", "organisation", "firm", "startup", "subsidiary",
)

_NON_ORG_NEG_HINTS = (
    "fruit", "unit", "si unit", "metric unit", "set of letters", "alphabet",
    "letter", "chemical element", "genus", "species", "food", "plant",
)

def _has_hint(text: str, hints: tuple) -> bool:
    """Whole-word search, so "unit" does not match "United"."""
    t = (text or "").lower()
    return any(re.search(rf"\b{re.escape(h)}\b", t) for h in hints)


def _looks_like_org_by_text(label: str, description: str) -> bool:
    l = (label or "").lower()
    d = (description or "").lower()

    if _has_hint(d, _NON_ORG_NEG_HINTS) and not any(k in d for k in _ORG_POS_HINTS):
        return False

    if any(k in d for k in _ORG_POS_HINTS):
        return True

    if any(t in l.split() for t in ("inc", "inc.", "corp", "corp.", "ltd", "ltd.", "plc", "group", "bank", "airways")):
        return True

    return False


def match_company(
    base_row: Dict[str, Any],
    client: WikidataClient,
    cfg: MatchConfig,
    top_k: int,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Find, score and enrich the best Wikidata match for one prepared input row.

    Returns the keyword arguments build_outputs() needs besides base_row.
    A failed Wikidata request gives status ERROR, never NO_MATCH.
    """
    log = log or (lambda _msg: None)
    q = base_row.get("normalized_name") or ""
    domain = base_row.get("normalized_domain") or None
    errors_before = client.error_count

    # 1) candidates by domain (if provided) + by name
    domain_candidates = client.search_candidates_by_domain(domain, top_k=top_k) if domain else []
    name_candidates = client.search_candidates(q, top_k=top_k)
    if not name_candidates:
        for fq in _fallback_name_queries(q, base_row.get("input_company_name") or ""):
            name_candidates = client.search_candidates(fq, top_k=top_k)
            if name_candidates:
                log(f"    fallback name query: {fq}")
                break

    # 2) dedupe
    seen = set()
    candidates = []
    for c in domain_candidates + name_candidates:
        qid = c.get("entity_id")
        if qid and qid not in seen:
            seen.add(qid)
            candidates.append(c)

    # 3) keep organizations (avoids fruit, units, species, etc.)
    removed_by_org_filter = False
    if candidates:
        # Domain results are already limited to organizations by the Wikidata query
        kept = [
            c for c in candidates
            if c.get("source") == "wikidata_domain"
            or _looks_like_org_by_text(c.get("label", ""), c.get("description", ""))
        ]
        if not kept:
            flags = client.orgish_flags([c["entity_id"] for c in candidates])
            if flags is None:  # type check unavailable: drop only the obvious non-organizations
                kept = [c for c in candidates if not _has_hint(c.get("description", ""), _NON_ORG_NEG_HINTS)]
            else:
                kept = [c for c in candidates if flags.get(c["entity_id"], False)]
        removed_by_org_filter = not kept
        candidates = kept
    log(f"    candidates after org filter: {len(candidates)}")

    # 4) fetch candidate websites so the supplied domain can be checked
    if domain:
        for c in candidates:
            if not c.get("candidate_website"):
                c["candidate_website"] = client.enrich_entity_minimal(c["entity_id"]).get("matched_website")

    # 5) score + classify + enrich the top match
    scored = score_candidates(
        normalized_name=q, normalized_domain=domain, candidates=candidates, cfg=cfg
    )
    if scored:
        confidence = float(scored[0]["confidence"])
        features = scored[0].get("features", {}) or {}
        domain_ok = features.get("domain_match", 0.0) >= 1.0
        status = classify_status(confidence, cfg, domain_ok)
        reason = match_reason(features)
        top_qid = scored[0]["entity_id"]
        if status == "WEAK" and domain_ok:
            flags = client.orgish_flags([top_qid]) or {}
            if flags.get(top_qid, True):
                status, reason = "LOW", "domain_match_override"
        enrichment = client.enrich_entity(top_qid)
        if client.error_count > errors_before:  # some lookups failed, so fields may be missing
            reason += "_partial_data"
    else:
        confidence, enrichment = 0.0, {}
        if client.error_count > errors_before:
            status, reason = "ERROR", "wikidata_unavailable"
        else:
            status = "NO_MATCH"
            reason = "no_org_candidates" if removed_by_org_filter else "no_candidates"

    log(f"    → {status} conf={confidence:.3f} reason={reason}")
    return {
        "scored_candidates": scored,
        "top_enrichment": enrichment,
        "match_status": status,
        "match_confidence": confidence,
        "match_reason_top": reason,
    }
