from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import pandas as pd
import streamlit as st

from src.enrichment import build_outputs
from src.matcher import match_company
from src.matching import MatchConfig
from src.preprocess import clean_website, extract_domain, normalize_company_name
from src.utils import SimpleJsonCache, row_to_dict, safe_str
from src.wikidata_client import WikidataClient


# -----------------------------
# Streamlit app
# -----------------------------
APP_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_PATH = str(APP_DIR / ".cache_wikidata.json")

# Default (recommended) enriched fields to include in the downloadable CSV.
# Anything not present in the actual output columns will be ignored.
RECOMMENDED_FIELDS = [
    "match_status",
    "match_confidence",
    "match_reason_top",
    "matched_entity_id",
    "matched_official_name",
    "matched_domain",
    "matched_website",
    "country",
    "region",
    "city_hq",
    "industry",
    "description_short",
    "founded_year",
    "employee_count",
    "parent_company",
    "stock_ticker",
    "stock_exchange",
]


def _infer_cols(df: pd.DataFrame) -> Tuple[str, Optional[str]]:
    """
    Try to infer company name + website/domain columns.
    Returns: (company_col, website_col_or_none)
    """
    cols = {c.lower().strip(): c for c in df.columns}

    company_candidates = ["company_name", "company", "name", "account_name"]
    website_candidates = ["website", "domain", "url", "homepage", "company_domain"]

    company_col = None
    for k in company_candidates:
        if k in cols:
            company_col = cols[k]
            break
    if company_col is None:
        raise ValueError("Couldn't find a company name column. Please include 'company_name' (recommended).")

    website_col = None
    for k in website_candidates:
        if k in cols:
            website_col = cols[k]
            break

    return company_col, website_col


def _prep_input(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the minimal columns required by the pipeline.
    Keeps the row order.
    """
    company_col, website_col = _infer_cols(df_raw)

    out = pd.DataFrame()
    out["input_company_name"] = df_raw[company_col].apply(safe_str)

    if website_col is None:
        out["input_website"] = None
    else:
        out["input_website"] = df_raw[website_col].apply(safe_str)

    out["company_name"] = out["input_company_name"].apply(safe_str)
    out["website"] = out["input_website"].apply(clean_website)
    out["normalized_name"] = out["company_name"].apply(normalize_company_name)
    out["normalized_domain"] = out["website"].apply(extract_domain)
    return out


@st.cache_resource(show_spinner=False)
def _get_client(user_agent: str, throttle_seconds: float, cache_enabled: bool, cache_path: str) -> Tuple[WikidataClient, SimpleJsonCache]:
    cache = SimpleJsonCache(path=cache_path, enabled=cache_enabled, max_items=20000)
    client = WikidataClient(
        user_agent=user_agent,
        throttle_seconds=float(throttle_seconds),
        cache=cache,
    )
    return client, cache


def _get_match_config() -> MatchConfig:
    # Mirrors config.yaml defaults (you can expose these as sliders if you want).
    return MatchConfig(
        w_name_fuzzy=0.45,
        w_name_tfidf=0.35,
        w_domain=0.20,
        thr_high=0.80,
        thr_medium=0.60,
        thr_low=0.45,
    )


def run_cie(
    prep_df: pd.DataFrame,
    client: WikidataClient,
    cache: SimpleJsonCache,
    top_k: int,
    log_cb: Optional[Callable[[str], None]] = None,
    log_every: int = 1,
) -> Tuple[pd.DataFrame, list[dict]]:
    mc = _get_match_config()

    enriched_rows: list[dict] = []
    audits: list[dict] = []

    progress = st.progress(0)
    status = st.empty()

    t0 = time.time()
    total = len(prep_df)

    log_every = max(int(log_every), 1)

    if log_cb:
        log_cb(f"Starting enrichment for {total} row(s)...")

    for i, (_, r) in enumerate(prep_df.iterrows(), start=1):
        base_row = row_to_dict(r)

        row_log = log_cb if log_cb and (i == 1 or i % log_every == 0 or i == total) else None
        if row_log:
            row_log(f"[{i}/{total}] {safe_str(base_row.get('input_company_name'))} • domain={safe_str(base_row.get('normalized_domain')) or '-'}")

        match = match_company(base_row, client, mc, top_k=top_k, log=row_log)
        enriched_row, audit = build_outputs(base_row=base_row, **match)

        enriched_rows.append(enriched_row)
        audits.append(audit)

        # UI updates
        if total:
            progress.progress(min(i / total, 1.0))
        if i == 1 or i % 10 == 0 or i == total:
            status.markdown(f"**Processed {i}/{total}** • elapsed {time.time() - t0:.1f}s")

    if log_cb:
        log_cb("Saving cache…")
    cache.save()
    status.empty()
    progress.empty()

    if log_cb:
        log_cb("Done ✅")

    return pd.DataFrame(enriched_rows), audits

def _download_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def main() -> None:
    st.set_page_config(page_title="CIE Demo", layout="wide")
    st.title("CIE Demo — Company Information Enrichment")
    st.caption("Enter one company or upload a CSV, then run the enrichment pipeline and download an enriched CSV.")

    # Persist results/logs across widget changes (so changing column selection doesn't re-run Wikidata calls).
    st.session_state.setdefault("cie_result", None)
    st.session_state.setdefault("cie_log_lines", [])
    st.session_state.setdefault("selected_enriched_cols", [])

    with st.sidebar:
        st.header("Input")
        mode = st.radio("Choose input method", ["Single company", "Upload CSV"], horizontal=False)

        st.divider()
        st.header("Run settings")

        # NOTE: Wikidata requests should include a descriptive User-Agent.
        default_ua = os.environ.get("CIE_USER_AGENT", "CIE-Demo/1.0 (https://github.com/56Percentt/cie-tool)")
        user_agent = st.text_input("User-Agent", value=default_ua, help="Wikidata requires a real contact: use your own email address or project URL.")

        throttle = st.slider("Throttle (seconds between requests)", 0.0, 2.0, 0.2, 0.1)
        top_k = st.slider("Candidates to retrieve (top_k)", 1, 15, 5, 1)
        log_every = st.slider("Log every N rows", 1, 50, 1, 1, help="Higher values reduce UI churn for large CSVs.")


        cache_enabled = st.checkbox("Enable on-disk cache", value=True)

        st.divider()
        st.header("Safety limits")
        max_rows = st.number_input("Max rows per run", min_value=1, max_value=5000, value=250, step=25)

        st.divider()
        if st.button("Clear Streamlit cache"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.toast("Cleared Streamlit cache.", icon="🧹")

    df_raw: Optional[pd.DataFrame] = None

    if mode == "Single company":
        c1, c2 = st.columns([2, 2])
        with c1:
            company = st.text_input("Company name", placeholder="e.g., Stripe")
        with c2:
            domain = st.text_input("Domain / website (optional)", placeholder="e.g., stripe.com")

        if company.strip():
            df_raw = pd.DataFrame([{"company_name": company.strip(), "website": domain.strip() if domain.strip() else None}])
            st.info("Tip: For best results, provide the company website/domain when you have it.")
    else:
        up = st.file_uploader("Upload a CSV", type=["csv"])
        if up is not None:
            df_raw = pd.read_csv(up)

            st.write("Preview of uploaded CSV:")
            st.dataframe(df_raw.head(25), width="stretch")

            st.caption("Your CSV should include a company name column (recommended: `company_name`) and optionally `website` or `domain`.")

    can_run = df_raw is not None and len(df_raw) > 0

    # Progress log panel (persisted in session_state)
    log_expander = st.expander("Progress log", expanded=True)
    with log_expander:
        log_box = st.empty()

        # Render current log
        if st.session_state.cie_log_lines:
            log_box.code("\n".join(st.session_state.cie_log_lines[-200:]), language="text")

        c_log1, c_log2 = st.columns([1, 1])
        with c_log1:
            if st.button("Clear log", disabled=not bool(st.session_state.cie_log_lines)):
                st.session_state.cie_log_lines = []
                log_box.empty()
        with c_log2:
            st.download_button(
                "Download log",
                data="\n".join(st.session_state.cie_log_lines).encode("utf-8"),
                file_name="cie_run_log.txt",
                mime="text/plain",
                disabled=not bool(st.session_state.cie_log_lines),
            )

    def _log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        st.session_state.cie_log_lines.append(f"{ts} {msg}")
        st.session_state.cie_log_lines = st.session_state.cie_log_lines[-2000:]
        log_box.code("\n".join(st.session_state.cie_log_lines[-200:]), language="text")

    run = st.button("▶ Run enrichment", type="primary", disabled=not can_run)

    if run and df_raw is not None:
        # New run: clear old log + old result
        st.session_state.cie_log_lines = []
        st.session_state.cie_result = None
        st.session_state.selected_enriched_cols = []

        if len(df_raw) > int(max_rows):
            st.error(f"CSV has {len(df_raw)} rows, which exceeds the demo limit ({max_rows}). Reduce rows or raise the limit in the sidebar.")
            st.stop()

        try:
            prep = _prep_input(df_raw)
        except Exception as e:
            st.error(str(e))
            st.stop()

        client, cache = _get_client(
            user_agent=user_agent,
            throttle_seconds=float(throttle),
            cache_enabled=bool(cache_enabled),
            cache_path=DEFAULT_CACHE_PATH,
        )

        with st.spinner("Running enrichment..."):
            client.refused = False  # the client is reused between runs
            enriched_df, audits = run_cie(
                prep,
                client=client,
                cache=cache,
                top_k=int(top_k),
                log_cb=_log,
                log_every=int(log_every),
            )
            st.session_state["wikidata_refused"] = client.refused

        # Persist full results in session_state so column selection doesn't re-run enrichment.
        st.session_state.cie_result = {
            "df_raw": df_raw,
            "enriched_df": enriched_df,
            "audits": audits,
            "ran_at": time.time(),
        }

    # ---- Display last results (if any) ----
    result = st.session_state.cie_result
    if result is not None:
        df_raw_res: pd.DataFrame = result["df_raw"]
        enriched_df: pd.DataFrame = result["enriched_df"]
        audits: list[dict] = result["audits"]

        # Merge back to original (keep original columns intact)
        new_cols = [c for c in enriched_df.columns if c not in df_raw_res.columns]
        merged_full = pd.concat([df_raw_res.reset_index(drop=True), enriched_df[new_cols].reset_index(drop=True)], axis=1)

        st.subheader("Run summary")
        if "match_status" in merged_full.columns:
            counts = merged_full["match_status"].value_counts(dropna=False).to_dict()
            cols = st.columns(6)
            for j, k in enumerate(["HIGH", "MEDIUM", "LOW", "WEAK", "NO_MATCH", "ERROR"]):
                cols[j].metric(k, int(counts.get(k, 0)))
        n_errors = int((enriched_df["match_status"] == "ERROR").sum())
        if n_errors:
            st.error(f"Wikidata could not be reached for {n_errors} row(s). They are marked ERROR, not NO_MATCH. Please try again later.")
        n_partial = int(enriched_df["match_reason_top"].fillna("").str.endswith("_partial_data").sum())
        if n_partial:
            st.warning(f"Some Wikidata lookups failed for {n_partial} row(s), so their details may be incomplete.")
        if st.session_state.get("wikidata_refused"):
            st.error("Wikidata refused the request (error 403). Set a User-Agent with a real contact address or project URL. You can change it under Run settings.")
        st.caption(
            f"Rows: {len(merged_full)} • Avg confidence: {float(merged_full.get('match_confidence', pd.Series([0])).fillna(0).mean()):.3f}"
        )

        # Column selection for output
        st.subheader("Output columns")

        if not new_cols:
            st.info("No enriched columns were produced for this run.")
            st.stop()

        recommended = [c for c in RECOMMENDED_FIELDS if c in new_cols]

        # Keep selection valid and initialize default selection once per run
        st.session_state.selected_enriched_cols = [c for c in st.session_state.selected_enriched_cols if c in new_cols]
        if not st.session_state.selected_enriched_cols:
            st.session_state.selected_enriched_cols = recommended or new_cols

        b1, b2, b3 = st.columns([1, 1, 1])
        with b1:
            if st.button("Use recommended", disabled=not bool(recommended)):
                st.session_state.selected_enriched_cols = recommended
        with b2:
            if st.button("Use all"):
                st.session_state.selected_enriched_cols = new_cols
        with b3:
            if st.button("Clear last result"):
                st.session_state.cie_result = None
                st.session_state.selected_enriched_cols = []
                st.rerun()

        selected_cols = st.multiselect(
            "Choose enriched fields to include in the downloadable CSV",
            options=new_cols,
            key="selected_enriched_cols",
        )

        merged_selected = pd.concat(
            [df_raw_res.reset_index(drop=True), enriched_df[selected_cols].reset_index(drop=True)],
            axis=1,
        )

        st.subheader("Enriched CSV")
        st.dataframe(merged_selected, width="stretch", height=520)

        st.download_button(
            "⬇ Download enriched CSV",
            data=_download_bytes(merged_selected),
            file_name="cie_enriched.csv",
            mime="text/csv",
        )

        with st.expander("Audit trail (first 3 rows)"):
            st.json(audits[:3])


if __name__ == "__main__":
    main()
