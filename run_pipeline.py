from __future__ import annotations

import json
import os
import time

import pandas as pd
import yaml

from src.preprocess import preprocess_input_csv
from src.utils import SimpleJsonCache, row_to_dict
from src.wikidata_client import WikidataClient
from src.matcher import match_company
from src.matching import MatchConfig
from src.enrichment import build_outputs


DATA_DICTIONARY = [
    ("input_company_name", "Original company name from input CSV.", "string"),
    ("input_website", "Original website from input CSV (may be blank).", "string/blank"),
    ("normalized_name", "Normalized company name used for retrieval/matching.", "string"),
    ("normalized_domain", "Domain extracted from input website (if provided).", "string/blank"),

    ("match_status", "Confidence bucket: HIGH/MEDIUM/LOW/WEAK. HIGH needs a matching website domain. NO_MATCH means no viable candidate was found. ERROR means Wikidata could not be reached.", "categorical"),
    ("match_confidence", "Probability-like match score (0–1).", "float"),
    ("match_reason_top", "Reason label for top match (domain_match/strong_name_match/ambiguous_name).", "string"),
    ("matched_entity_id", "Wikidata entity id (QID) for selected match.", "string/blank"),
    ("matched_official_name", "Best available official name for matched entity.", "string/blank"),
    ("matched_website", "Matched entity website (best-effort).", "string/blank"),
    ("matched_domain", "Domain parsed from matched_website.", "string/blank"),

    ("country", "Country label for matched entity (best-effort).", "string/blank"),
    ("region", "Region derived from Wikidata continent (P30) via country.", "string/blank"),
    ("city_hq", "Headquarters location label (best-effort).", "string/blank"),
    ("industry", "Industry label from Wikidata (P452) if available.", "string/blank"),
    ("description_short", "Short description (best-effort).", "string/blank"),

    ("founded_year", "Founded year (YYYY) if available.", "string/blank"),
    ("employee_count", "Employee count if available.", "string/blank"),
    ("parent_company", "Parent company label if available.", "string/blank"),

    # Only keep stock_ticker (actual ticker text) + stock_exchange
    ("stock_ticker", "Stock ticker symbol (best-effort, via qualifier P249 on P414 statement).", "string/blank"),
    ("stock_exchange", "Stock exchange label (Wikidata P414) if available.", "string/blank"),

    ("field_coverage_score", "Share (0–1) of key enrichment fields filled for this row.", "float"),
    ("provenance_summary", "High-level provenance summary (MVP: 'wikidata' when matched).", "string"),
    ("row_last_updated", "UTC timestamp when row was generated.", "string"),
]


def write_data_dictionary(path: str) -> None:
    lines = []
    lines.append("# Output Data Dictionary (enriched.csv)\n\n")
    lines.append("| Column | Type | Description |\n")
    lines.append("|---|---|---|\n")
    for col, desc, typ in DATA_DICTIONARY:
        lines.append(f"| {col} | {typ} | {desc} |\n")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main() -> None:
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    input_csv = cfg["io"]["input_csv"]
    out_csv = cfg["io"]["enriched_csv"]
    out_audit = cfg["io"]["audit_jsonl"]
    out_summary = cfg["io"]["summary_md"]
    out_dict = "outputs/data_dictionary.md"

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_audit) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(out_summary) or ".", exist_ok=True)

    cache_cfg = cfg["cache"]
    cache = SimpleJsonCache(
        path=cache_cfg["path"],
        enabled=bool(cache_cfg["enabled"]),
        max_items=int(cache_cfg.get("max_items", 20000)),
    )

    wd_cfg = cfg["retrieval"]
    client = WikidataClient(
        user_agent=wd_cfg["user_agent"],
        throttle_seconds=float(wd_cfg["throttle_seconds"]),
        cache=cache,
    )

    m_cfg = cfg["matching"]
    mc = MatchConfig(
        w_name_fuzzy=float(m_cfg["weights"]["name_fuzzy"]),
        w_name_tfidf=float(m_cfg["weights"]["name_tfidf"]),
        w_domain=float(m_cfg["weights"]["domain_match"]),
        thr_high=float(m_cfg["thresholds"]["high"]),
        thr_medium=float(m_cfg["thresholds"]["medium"]),
        thr_low=float(m_cfg["thresholds"]["low"]),
    )

    prep = preprocess_input_csv(input_csv)
    df = prep.df

    t0 = time.time()
    print("Starting pipeline...", flush=True)

    enriched_rows = []
    stats = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "WEAK": 0, "NO_MATCH": 0, "ERROR": 0}

    with open(out_audit, "w", encoding="utf-8") as audit_f:
        for i, (_, r) in enumerate(df.iterrows(), start=1):
            base_row = row_to_dict(r)
            if i % 50 == 0:
                print(f"Processed {i} rows in {time.time() - t0:.1f}s", flush=True)

            match = match_company(base_row, client, mc, top_k=int(wd_cfg["top_k"]))
            enriched_row, audit = build_outputs(base_row=base_row, **match)
            status = match["match_status"]

            enriched_rows.append(enriched_row)
            stats[status] += 1
            audit_f.write(json.dumps(audit, ensure_ascii=False) + "\n")

    out_df = pd.DataFrame(enriched_rows)
    out_df.to_csv(out_csv, index=False)

    cache.save()

    if client.error_count:
        print(f"Warning: {client.error_count} Wikidata request(s) failed, so some details may be missing.")
    if client.refused:
        print("Wikidata refused the request (error 403). Set a User-Agent with a real contact address or project URL. Edit user_agent in config.yaml.")

    total = len(out_df)
    avg_conf = float(out_df["match_confidence"].fillna(0).mean()) if total else 0.0
    avg_cov = float(out_df["field_coverage_score"].fillna(0).mean()) if total else 0.0

    cov_cols = [
        "matched_website",
        "matched_domain",
        "country",
        "region",
        "industry",
        "description_short",
        "founded_year",
        "employee_count",
        "parent_company",
        "stock_ticker",
        "stock_exchange",
        "city_hq",
    ]
    cov_lines = []
    for c in cov_cols:
        pct = 0.0 if total == 0 else (out_df[c].notna() & (out_df[c].astype(str).str.strip() != "")).mean()
        cov_lines.append(f"- {c}: {pct:.0%}")

    md = []
    md.append("# CIE MVP Run Summary\n\n")
    md.append(f"- Total rows: {total}\n")
    md.append(
        f"- HIGH: {stats['HIGH']} | MEDIUM: {stats['MEDIUM']} | LOW: {stats['LOW']} | WEAK: {stats['WEAK']} | NO_MATCH: {stats['NO_MATCH']} | ERROR: {stats['ERROR']}\n"
    )
    md.append(f"- Average match confidence: {avg_conf:.3f}\n")
    md.append(f"- Average field coverage score: {avg_cov:.3f}\n")
    md.append("\n## Field coverage\n")
    md.extend([line + "\n" for line in cov_lines])
    md.append("\n## Outputs\n")
    md.append(f"- Enriched CSV: `{out_csv}`\n")
    md.append(f"- Audit trail (JSONL): `{out_audit}`\n")
    md.append(f"- Data dictionary: `{out_dict}`\n")

    with open(out_summary, "w", encoding="utf-8") as f:
        f.writelines(md)

    write_data_dictionary(out_dict)

    print("✅ Done")
    print(f"Saved: {out_csv}")
    print(f"Saved: {out_audit}")
    print(f"Saved: {out_summary}")
    print(f"Saved: {out_dict}")


if __name__ == "__main__":
    main()
