"""Interactive Streamlit application for PlagiSense AI."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from database.database import (
    clear_analysis_history,
    delete_analysis,
    delete_reference_document,
    get_analysis_details,
    get_analysis_history,
    get_analysis_count,
    get_reference_documents,
    initialize_database,
    save_analysis,
    save_reference_document,
    seed_module1_reference_documents,
)
from reports.report_generator import generate_html_report, generate_pdf_report
from src.extraction import DEFAULT_MAX_FILE_SIZE, extract_text, validate_upload
from src.integration import analyze_essay, load_available_models

st.set_page_config(
    page_title="PlagiSense AI",
    page_icon=":material/scan:",
    layout="wide",
    initial_sidebar_state="expanded",
)

_HIGHLIGHT_COLORS = {
    "exact match": "red",
    "near-duplicate match": "orange",
    "potential paraphrase": "blue",
    "model-flagged similarity": "violet",
}
_CATEGORY_OPTIONS = [
    "exact match",
    "near-duplicate match",
    "potential paraphrase",
    "model-flagged similarity",
]


@st.cache_resource
def cached_model_bundles() -> dict[str, Any]:
    return load_available_models()


def _escape_markdown_inline(text: str) -> str:
    """Escape Markdown and LaTeX delimiters for safe inline sentence rendering."""
    escaped = text.replace("\\", "\\\\")
    for ch in ("$", "*", "_", "`", "[", "]", "~"):
        escaped = escaped.replace(ch, f"\\{ch}")
    return escaped


def _render_highlighted_essay(
    sentences: list[dict[str, Any]],
    active_categories: set[str],
    min_sbert: float,
    search_term: str,
) -> None:
    """Render essay sentences inline with color-coded highlights matching active filters."""
    if not sentences:
        return
    st.caption(
        ":red-badge[Exact match] :orange-badge[Near-duplicate] "
        ":blue-badge[Potential paraphrase] :violet-badge[Model-flagged]"
    )
    query_cf = search_term.strip().casefold()
    rendered_parts: list[str] = []
    for item in sentences:
        sent = str(item.get("submitted_sentence", "")).strip()
        if not sent:
            continue
        safe_sent = _escape_markdown_inline(sent)
        cat = str(item.get("category", ""))
        sbert = float(item.get("similarity_measurements", {}).get("sbert_similarity", 0.0))
        ref_name = str(item.get("reference_name") or "").casefold()
        matches_filter = (
            cat in active_categories
            and sbert >= min_sbert
            and (not query_cf or query_cf in sent.casefold() or query_cf in ref_name)
        )
        color = _HIGHLIGHT_COLORS.get(cat) if matches_filter else None
        rendered_parts.append(f":{color}-background[{safe_sent}]" if color else safe_sent)
    with st.container(border=True):
        st.markdown(" ".join(rendered_parts))


def _render_interactive_charts(sentences: list[dict[str, Any]]) -> None:
    """Render interactive ECharts visualizations for category counts and sentence profile."""
    if not sentences:
        return

    counts_df = pd.DataFrame(
        [
            {
                "Category": cat.title(),
                "Sentences": sum(1 for item in sentences if item.get("category") == cat),
            }
            for cat in [*_CATEGORY_OPTIONS, "no significant match"]
        ]
    )

    profile_rows = []
    for item in sentences:
        meas = item.get("similarity_measurements", {})
        profile_rows.append(
            {
                "Sentence": f"S{int(item.get('sentence_index', 0)) + 1}",
                "SBERT semantic": round(float(meas.get("sbert_similarity", 0.0)), 3),
                "TF-IDF cosine": round(float(meas.get("tfidf_cosine_similarity", 0.0)), 3),
                "Word n-gram": round(float(meas.get("word_ngram_similarity", 0.0)), 3),
            }
        )
    profile_df = pd.DataFrame(profile_rows)

    col_left, col_right = st.columns(2)
    with col_left.container(border=True, height="stretch"):
        st.markdown("**Detection breakdown**")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 120, "right": 24, "top": 16, "bottom": 28},
                "dataset": {"source": counts_df},
                "xAxis": {"type": "value", "minInterval": 1},
                "yAxis": {"type": "category", "inverse": True},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "Sentences", "y": "Category"},
                        "label": {"show": True, "position": "right"},
                    }
                ],
            },
            height=240,
            key="category_breakdown_chart",
            alt="Sentence counts across detection categories",
        )

    with col_right.container(border=True, height="stretch"):
        st.markdown("**Sentence-by-sentence similarity profile**")
        chart_option: dict[str, Any] = {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 0},
            "grid": {"left": 44, "right": 18, "top": 34, "bottom": 36},
            "dataset": {"source": profile_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0, "max": 1},
            "series": [
                {"type": "line", "name": "SBERT semantic", "smooth": True, "encode": {"x": "Sentence", "y": "SBERT semantic"}},
                {"type": "line", "name": "TF-IDF cosine", "smooth": True, "encode": {"x": "Sentence", "y": "TF-IDF cosine"}},
                {"type": "bar", "name": "Word n-gram", "encode": {"x": "Sentence", "y": "Word n-gram"}},
            ],
        }
        if len(profile_df) > 12:
            chart_option["dataZoom"] = [{"type": "inside"}, {"type": "slider", "height": 18}]
        st.echarts_chart(
            chart_option,
            height=240,
            key="sentence_profile_chart",
            alt="SBERT, TF-IDF, and word n-gram similarity scores across essay sentences",
        )


def _show_analysis(analysis: dict[str, Any]) -> None:
    summary = analysis["summary"]
    sentences = analysis["sentences"]
    retrieval_stats = analysis.get("retrieval_stats", {})

    kpi_cols = st.columns(4)
    kpi_cols[0].metric(
        "Similarity coverage",
        f"{summary['overall_similarity_indicator']:.1f}%",
        help="Flagged sentence words divided by total essay words. Screening indicator only, not definitive proof.",
        border=True,
        height="stretch",
    )
    kpi_cols[1].metric(
        "Suspicious sentences",
        f"{summary['suspicious_count']} / {summary['total_sentences']}",
        border=True,
        height="stretch",
    )
    kpi_cols[2].metric(
        "Exact & near-duplicate",
        summary["exact_match_count"] + summary["near_duplicate_count"],
        border=True,
        height="stretch",
    )
    kpi_cols[3].metric(
        "Potential paraphrases",
        summary["potential_paraphrase_count"] + summary["model_flagged_count"],
        border=True,
        height="stretch",
    )

    if retrieval_stats:
        st.caption(
            f"Screening indicator only · LSH searched {retrieval_stats.get('avg_lsh_candidates_per_sentence', 0):.1f} "
            f"of {retrieval_stats.get('total_reference_passages', 0)} passages/sentence "
            f"({retrieval_stats.get('lsh_candidate_reduction_pct', 0):.1f}% reduction) in "
            f"{analysis.get('processing_time_sec', 0):.2f}s"
        )

    _render_interactive_charts(sentences)

    findings = [
        item for item in sentences if item.get("category") != "no significant match"
    ]
    if not findings:
        st.success(
            "No significant matches were found in the current reference library.",
            icon=":material/check_circle:",
        )
        _render_highlighted_essay(sentences, set(), 0.0, "")
        return

    # Interactive filter toolbar
    with st.container(horizontal=True, vertical_alignment="bottom"):
        selected_categories = st.pills(
            "Category filter",
            options=_CATEGORY_OPTIONS,
            default=_CATEGORY_OPTIONS,
            selection_mode="multi",
            key="result_category_filter",
            format_func=lambda c: c.title(),
        )
        min_sbert = st.slider(
            "Min semantic score",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key="result_min_sbert",
        )
        search_term = st.text_input(
            "Filter matches",
            type="search",
            placeholder="Search text or source…",
            key="result_search_query",
        )

    active_categories = set(selected_categories or [])
    query_cf = search_term.strip().casefold()
    filtered_findings = [
        item
        for item in findings
        if item.get("category") in active_categories
        and float(item.get("similarity_measurements", {}).get("sbert_similarity", 0.0)) >= min_sbert
        and (
            not query_cf
            or query_cf in str(item.get("submitted_sentence", "")).casefold()
            or query_cf in str(item.get("reference_name") or "").casefold()
        )
    ]

    highlight_view, compare_view = st.tabs(
        [":material/ink_highlighter: Highlighted essay", ":material/compare: Source comparisons"]
    )
    with highlight_view:
        _render_highlighted_essay(sentences, active_categories, min_sbert, search_term)

    with compare_view:
        if not filtered_findings:
            st.info("No matches fit the current filters.")
        else:
            table_df = pd.DataFrame(
                [
                    {
                        "#": int(item.get("sentence_index", 0)) + 1,
                        "Category": str(item.get("category", "")).title(),
                        "Reference": item.get("reference_name") or "Unknown",
                        "Submitted sentence": item.get("submitted_sentence", ""),
                        "SBERT": round(float(item.get("similarity_measurements", {}).get("sbert_similarity", 0.0)), 3),
                        "TF-IDF": round(float(item.get("similarity_measurements", {}).get("tfidf_cosine_similarity", 0.0)), 3),
                        "Word n-gram": round(float(item.get("similarity_measurements", {}).get("word_ngram_similarity", 0.0)), 3),
                    }
                    for item in filtered_findings
                ]
            )
            event = st.dataframe(
                table_df,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="findings_selector_table",
                column_config={
                    "#": st.column_config.NumberColumn("#", width="small"),
                    "SBERT": st.column_config.ProgressColumn("SBERT", min_value=0.0, max_value=1.0, format="%.2f"),
                    "TF-IDF": st.column_config.ProgressColumn("TF-IDF", min_value=0.0, max_value=1.0, format="%.2f"),
                    "Word n-gram": st.column_config.ProgressColumn("Word n-gram", min_value=0.0, max_value=1.0, format="%.2f"),
                },
                alt="Interactive table of suspicious sentences; select a row to compare against its source",
            )
            selected_rows = event.selection.rows if event and event.selection else []
            chosen_idx = selected_rows[0] if selected_rows else 0
            if chosen_idx >= len(filtered_findings):
                chosen_idx = 0
            chosen = filtered_findings[chosen_idx]

            with st.container(border=True):
                st.markdown(
                    f"**Sentence #{int(chosen.get('sentence_index', 0)) + 1} · "
                    f"{str(chosen.get('category', '')).title()}** · "
                    f"Source: `{chosen.get('reference_name') or 'Unknown'}`"
                )
                left_cmp, right_cmp = st.columns(2)
                with left_cmp:
                    st.caption("Submitted sentence")
                    st.write(chosen.get("submitted_sentence", ""))
                with right_cmp:
                    st.caption("Matching reference passage")
                    st.write(chosen.get("matched_passage") or "No passage available.")
                preds = chosen.get("classifier_predictions", {})
                badge_parts = []
                for mname, pred in preds.items():
                    if pred:
                        badge_parts.append(
                            f"{mname.replace('_', ' ').title()}: **{pred['prediction']}** "
                            f"(confidence {pred.get('model_confidence')})"
                        )
                if badge_parts:
                    st.caption(" · ".join(badge_parts))


try:
    initialize_database()
except sqlite3.Error as error:
    st.error(f"Could not initialize the application database: {error}")
    st.stop()

try:
    model_bundles = cached_model_bundles()
    model_load_error = None
except RuntimeError as error:
    model_bundles = {}
    model_load_error = str(error)

reference_documents = get_reference_documents()
history = get_analysis_history()
history_total = get_analysis_count()

with st.sidebar:
    st.markdown("## PlagiSense AI")
    st.caption("Intelligent Essay Plagiarism Detection System")
    st.metric("Reference documents", len(reference_documents), border=True)
    st.metric("Completed analyses", history_total, border=True)
    if model_bundles:
        st.badge(f"{len(model_bundles)} ML models active", icon=":material/check:", color="green")
    else:
        st.badge("Heuristic similarity mode", icon=":material/tune:", color="orange")
    st.caption("Essay text is analyzed in memory and saved only if you enable retention.")

st.title("PlagiSense AI", icon=":material/scan:")
st.caption("Intelligent Essay Plagiarism Detection System")
if model_load_error:
    st.error(f"Model loading issue (running similarity heuristics only): {model_load_error}")

analyze_tab, references_tab, history_tab = st.tabs(
    [":material/analytics: Analyze essay", ":material/library_books: Reference library", ":material/history: History"]
)

with analyze_tab:
    input_mode = st.segmented_control(
        "Essay input method",
        options=["Upload file", "Paste text"],
        default="Upload file",
        key="essay_input_mode",
        label_visibility="collapsed",
    )

    essay_text = ""
    essay_error = None
    essay_bytes = b""
    essay_filename = "pasted_essay.txt"

    if input_mode == "Paste text":
        pasted = st.text_area(
            "Paste essay text",
            height=170,
            placeholder="Paste an essay or paragraph to screen against the reference library…",
            key="pasted_essay_text",
        )
        if pasted.strip():
            essay_text = pasted.strip()
            essay_bytes = essay_text.encode("utf-8")
            st.caption(f"{len(essay_text.split()):,} words ready for analysis")
    else:
        uploaded_essay = st.file_uploader(
            "Upload essay (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt"],
            key="essay_upload",
            help=f"Max {DEFAULT_MAX_FILE_SIZE // (1024 * 1024)} MB per file.",
        )
        if uploaded_essay is not None:
            essay_filename = uploaded_essay.name
            essay_bytes = uploaded_essay.getvalue()
            try:
                validate_upload(essay_filename, len(essay_bytes))
                essay_text = extract_text(essay_bytes, essay_filename)
                st.success(f"Ready: {essay_filename} ({len(essay_bytes):,} bytes)")
                preview_exp = st.expander("Preview extracted text", expanded=False)
                with preview_exp:
                    st.text(essay_text[:2500] + ("…" if len(essay_text) > 2500 else ""))
            except (ValueError, RuntimeError, ImportError) as error:
                essay_error = str(error)
                st.error(essay_error)

    can_analyze = bool(essay_text and reference_documents and essay_error is None)
    if not reference_documents:
        st.warning("Add or load at least one reference document in the Reference library tab.")

    with st.container(horizontal=True, vertical_alignment="center"):
        run_clicked = st.button(
            "Analyze essay",
            type="primary",
            icon=":material/search_check:",
            key="analyze_essay_button",
            disabled=not can_analyze,
        )
        retain_content = st.toggle(
            "Save essay text to history",
            value=False,
            key="retain_content_checkbox",
            disabled=not bool(essay_text),
        )

    if run_clicked and can_analyze:
        progress = st.progress(0, text="Preparing analysis")

        def update_progress(fraction: float, stage: str) -> None:
            progress.progress(min(max(fraction, 0.0), 1.0), text=stage)

        try:
            with st.spinner("Running MinHash/LSH retrieval, Sentence-BERT, and classifiers..."):
                result = analyze_essay(
                    essay_text,
                    reference_documents,
                    model_bundles=model_bundles,
                    progress_callback=update_progress,
                )
                analysis_id = save_analysis(
                    essay_filename,
                    Path(essay_filename).suffix.lower().lstrip(".") or "txt",
                    len(essay_bytes),
                    result,
                    essay_text=essay_text,
                    retain_content=retain_content,
                )
            st.session_state["current_analysis"] = {
                "filename": essay_filename,
                "upload_sha256": hashlib.sha256(essay_bytes).hexdigest(),
                "analysis": result,
                "essay_text": essay_text,
                "analysis_id": analysis_id,
            }
            st.success(f"Analysis complete (record #{analysis_id}).")
        except (ValueError, RuntimeError, OSError, ImportError, sqlite3.Error) as error:
            st.error(f"Analysis could not be completed: {error}")

    st.divider()
    st.subheader("Internet source discovery")
    st.caption(
        "Manually search academic indexes and the public web for candidate sources. "
        "Only selected sentence excerpts are sent as search queries; the full essay is not uploaded."
    )
    internet_col1, internet_col2 = st.columns(2)
    with internet_col1:
        search_academic = st.checkbox("Academic papers (OpenAlex + Semantic Scholar)", value=True,
                                      key="internet_academic_enabled")
        search_crossref = st.checkbox("Also search Crossref", value=False,
                                      key="internet_crossref_enabled")
    with internet_col2:
        search_general_web = st.checkbox("General websites (Brave Search)", value=True,
                                         key="internet_web_enabled")
        query_limit = st.slider("Maximum search excerpts", 1, 8, 4,
                                key="internet_query_limit")
    internet_clicked = st.button(
        "Start Internet Scan", type="secondary", icon=":material/travel_explore:",
        key="internet_scan_button",
        disabled=not bool(essay_text and (search_academic or search_general_web)),
    )
    if internet_clicked:
        from src.online_search import search_online_sources
        try:
            with st.spinner("Searching selected academic and web indexes..."):
                internet_result = search_online_sources(
                    essay_text,
                    include_academic=search_academic,
                    include_web=search_general_web,
                    include_crossref=search_crossref,
                    max_queries=int(query_limit),
                    per_provider=5,
                )
            st.session_state["current_internet_scan"] = {
                "essay_sha256": hashlib.sha256(essay_bytes).hexdigest(),
                "result": internet_result,
            }
        except Exception as error:
            st.error(f"Internet scan could not be completed: {error}")

    saved_internet_scan = st.session_state.get("current_internet_scan")
    if saved_internet_scan and saved_internet_scan.get("essay_sha256") == (
        hashlib.sha256(essay_bytes).hexdigest() if essay_bytes else None
    ):
        online_result = saved_internet_scan["result"]
        st.markdown("**Internet discovery results**")
        st.caption(
            f"{len(online_result.get('queries', []))} query excerpts · "
            f"{len(online_result.get('sources', []))} unique candidate sources"
        )
        if online_result.get("errors"):
            with st.expander("Provider messages", expanded=False):
                for message in online_result["errors"]:
                    st.warning(message)
        if online_result.get("sources"):
            for source in online_result["sources"]:
                with st.container(border=True):
                    st.markdown(f"**{source.get('title', 'Untitled source')}**")
                    st.caption(
                        f"{source.get('provider', 'Provider')} · "
                        f"{source.get('source_type', 'source')} · "
                        f"{source.get('retrieval_status', 'metadata_only')}"
                    )
                    if source.get("publication_year"):
                        st.caption(f"Publication year: {source['publication_year']}")
                    if source.get("authors"):
                        st.caption("Authors: " + ", ".join(source["authors"][:5]))
                    if source.get("abstract"):
                        st.write(str(source["abstract"])[:700])
                    if source.get("url"):
                        st.markdown(f"[Open source]({source['url']})")
            st.caption(
                "Discovery results are candidate sources. You can now retrieve and compare "
                "a small number of accessible public HTML/text pages."
            )
            max_pages = st.slider(
                "Maximum public pages to retrieve", 1, 5, 3,
                key="internet_page_limit",
            )
            use_semantic = st.checkbox(
                "Include Sentence-BERT semantic comparison (may load model weights)",
                value=False, key="internet_semantic_compare",
            )
            compare_clicked = st.button(
                "Retrieve pages and compare passages",
                key="retrieve_compare_online",
                disabled=not bool(online_result.get("sources")),
            )
            if compare_clicked:
                from src.source_fetcher import fetch_public_page, SourceFetchError
                from src.web_comparison import compare_with_source
                comparisons = []
                fetch_errors = []
                candidate_sources = [
                    item for item in online_result["sources"]
                    if item.get("url", "").startswith(("http://", "https://"))
                ][:int(max_pages)]
                with st.spinner("Checking access rules and comparing public source pages..."):
                    for source_meta in candidate_sources:
                        try:
                            page = fetch_public_page(source_meta["url"])
                            merged_source = {**source_meta, **page}
                            comparisons.append(compare_with_source(
                                essay_text, merged_source,
                                include_semantic=bool(use_semantic),
                            ))
                        except (SourceFetchError, RuntimeError, OSError, ImportError, ValueError) as error:
                            fetch_errors.append(
                                f"{source_meta.get('title', source_meta.get('url'))}: {error}"
                            )
                st.session_state["current_online_comparisons"] = {
                    "essay_sha256": hashlib.sha256(essay_bytes).hexdigest(),
                    "comparisons": comparisons,
                    "errors": fetch_errors,
                }

            saved_comparisons = st.session_state.get("current_online_comparisons")
            if saved_comparisons and saved_comparisons.get("essay_sha256") == hashlib.sha256(essay_bytes).hexdigest():
                st.markdown("**Passage comparison results**")
                for message in saved_comparisons.get("errors", []):
                    st.warning(message)
                for comparison in saved_comparisons.get("comparisons", []):
                    source_meta = comparison.get("source", {})
                    with st.container(border=True):
                        st.markdown(f"**{source_meta.get('title', 'Retrieved source')}**")
                        if source_meta.get("url"):
                            st.markdown(f"[Open original source]({source_meta['url']})")
                        st.caption(
                            f"{comparison.get('compared_essay_sentences', 0)} essay sentences · "
                            f"{comparison.get('source_sentence_count', 0)} source sentences"
                        )
                        matches = comparison.get("matches", [])
                        if not matches:
                            st.info("No candidate passage exceeded the screening thresholds.")
                        for match in matches:
                            st.markdown(f"**Essay sentence {match['essay_sentence_index'] + 1}**")
                            st.write(match["essay_sentence"])
                            for candidate in match["best_candidates"][:2]:
                                st.write("Source passage: " + candidate["source_passage"])
                                st.caption(
                                    f"Word n-gram: {candidate['word_ngram_similarity']:.3f} · "
                                    f"Character n-gram: {candidate['char_ngram_similarity']:.3f} · "
                                    f"Exact: {candidate['exact_match_indicator']:.3f}"
                                    + (
                                        f" · Semantic: {candidate['semantic_similarity']:.3f}"
                                        if candidate.get("semantic_similarity") is not None else ""
                                    )
                                )
                st.warning(
                    "Similarity candidates are not proof of plagiarism. Review the original "
                    "sources and context before drawing conclusions."
                )
        else:
            st.info("No candidate sources were returned. Check provider configuration and try again.")

    current_analysis = st.session_state.get("current_analysis")
    current_hash = hashlib.sha256(essay_bytes).hexdigest() if essay_bytes else None
    if current_analysis and (not essay_bytes or current_analysis["upload_sha256"] != current_hash):
        current_analysis = None

    if current_analysis:
        _show_analysis(current_analysis["analysis"])
        report_html = generate_html_report(
            current_analysis["filename"],
            current_analysis["analysis"],
            essay_text=current_analysis["essay_text"],
        )
        safe_name = Path(current_analysis["filename"]).stem.replace(" ", "_")
        with st.container(horizontal=True):
            st.download_button(
                "Download HTML report",
                data=report_html,
                file_name=f"{safe_name}_plagisense_report.html",
                mime="text/html",
                icon=":material/download:",
                key="download_html_report",
            )
            try:
                report_pdf = generate_pdf_report(
                    current_analysis["filename"],
                    current_analysis["analysis"],
                    essay_text=current_analysis["essay_text"],
                )
            except (RuntimeError, ImportError, OSError) as error:
                st.error(f"PDF report could not be generated: {error}")
            else:
                st.download_button(
                    "Download PDF report",
                    data=report_pdf,
                    file_name=f"{safe_name}_plagisense_report.pdf",
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    key="download_pdf_report",
                )

with references_tab:
    with st.container(horizontal=True, vertical_alignment="center"):
        ref_search = st.text_input(
            "Search reference library",
            type="search",
            placeholder="Filter references by filename…",
            label_visibility="collapsed",
            key="ref_search_input",
        )
        with st.popover("Load Module 1 samples", icon=":material/library_add:"):
            seed_limit = st.number_input(
                "PAN-PC-11 documents to load",
                min_value=5,
                max_value=100,
                value=25,
                step=5,
                key="seed_limit_input",
            )
            if st.button(
                "Load references",
                type="primary",
                key="seed_module1_button",
                width="stretch",
            ):
                try:
                    seed_res = seed_module1_reference_documents(limit=int(seed_limit))
                    st.success(
                        f"Inserted {seed_res['inserted']} new document(s). "
                        f"Total: {seed_res['total_references']}."
                    )
                    st.rerun()
                except (FileNotFoundError, ValueError, sqlite3.Error) as error:
                    st.error(f"Could not load Module 1 references: {error}")

    uploaded_references = st.file_uploader(
        "Add reference documents (PDF, DOCX, or TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="reference_uploads",
    )
    if uploaded_references and st.button(
        f"Save {len(uploaded_references)} reference file(s)",
        type="primary",
        icon=":material/upload_file:",
        key="add_references_button",
    ):
        added = 0
        for reference_file in uploaded_references:
            content_bytes = reference_file.getvalue()
            try:
                file_type = validate_upload(reference_file.name, len(content_bytes))
                content = extract_text(content_bytes, reference_file.name)
                save_reference_document(
                    reference_file.name,
                    file_type.lstrip("."),
                    len(content_bytes),
                    content,
                )
                added += 1
            except (ValueError, RuntimeError, ImportError, sqlite3.Error) as error:
                st.error(f"{reference_file.name}: {error}")
        if added:
            st.success(f"Saved {added} reference document(s).")
            st.rerun()

    filtered_refs = [
        item
        for item in reference_documents
        if not ref_search.strip()
        or ref_search.strip().casefold() in item.get("filename", "").casefold()
    ]
    if filtered_refs:
        ref_event = st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Filename": item.get("filename", "Reference"),
                        "Type": str(item.get("file_type", "txt")).upper(),
                        "Size (KB)": round(float(item.get("file_size", 0)) / 1024, 1),
                        "Added": item.get("created_at", ""),
                    }
                    for item in filtered_refs
                ]
            ),
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="reference_table",
            alt="Reference documents stored in SQLite; select a row to inspect or remove",
        )
        sel_ref_rows = ref_event.selection.rows if ref_event and ref_event.selection else []
        if sel_ref_rows:
            chosen_ref = filtered_refs[sel_ref_rows[0]]
            with st.container(border=True):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"**{chosen_ref.get('filename')}**")
                    if st.button(
                        "Remove",
                        icon=":material/delete:",
                        key="delete_reference_button",
                    ):
                        delete_reference_document(chosen_ref["id"])
                        st.success(f"Removed {chosen_ref['filename']}.")
                        st.rerun()
                st.text(str(chosen_ref.get("content", ""))[:600] + "…")
    else:
        st.info("No matching reference documents found.")

with history_tab:
    if history_total:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"{history_total} saved analysis record(s)")
            with st.popover("Clear all history", icon=":material/delete_sweep:"):
                st.warning(
                    "This permanently deletes all analysis history and sentence-level "
                    "results. Reference documents and model files will not be affected."
                )
                if st.button(
                    "Confirm clear all history",
                    type="primary",
                    key="confirm_clear_analysis_history",
                ):
                    try:
                        deleted_count = clear_analysis_history()
                    except sqlite3.Error:
                        st.error(
                            "History could not be cleared because the database operation failed. "
                            "No partial deletion was committed."
                        )
                    else:
                        st.session_state.pop("history_table", None)
                        st.success(f"Deleted {deleted_count} analysis record(s).")
                        st.rerun()

    if history:
        st.caption(
            f"Showing the {len(history)} most recent analyses out of {history_total} total."
        )
        history_df = pd.DataFrame(
            [
                {
                    "ID": item["id"],
                    "Essay": item["filename"],
                    "Date": item["created_at"],
                    "Coverage (%)": item["overall_similarity_indicator"],
                    "Suspicious": item["suspicious_count"],
                    "Exact": item["exact_match_count"],
                    "Near dup": item["near_duplicate_count"],
                    "Paraphrase": item["potential_paraphrase_count"],
                    "Retained": bool(item["retained_content"]),
                }
                for item in history
            ]
        )
        hist_event = st.dataframe(
            history_df,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="history_table",
            column_config={
                "Coverage (%)": st.column_config.ProgressColumn(
                    "Coverage (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
            },
            alt="Saved analysis history; select any row to inspect sentence results",
        )
        sel_hist_rows = hist_event.selection.rows if hist_event and hist_event.selection else []
        selected_history_id = history[sel_hist_rows[0]]["id"] if sel_hist_rows else history[0]["id"]
        details = get_analysis_details(selected_history_id)
        if details:
            st.caption(
                f"Details for analysis #{selected_history_id} ({details['filename']})"
            )
            detail_results = [
                {
                    "Sentence": row["submitted_sentence"] or "(not retained)",
                    "Category": row["category"],
                    "Reference": row["reference_name"] or "(none)",
                    "Matched passage": row["matched_passage"] or "(not retained)",
                }
                for row in details.get("results", [])
            ]
            st.dataframe(
                pd.DataFrame(detail_results),
                hide_index=True,
                alt="Sentence-level results for the selected analysis",
            )
            with st.popover("Delete this analysis", icon=":material/delete:"):
                st.warning(
                    f"Delete analysis #{selected_history_id} and its stored result rows? "
                    "This action cannot be undone."
                )
                if st.button(
                    "Confirm delete analysis",
                    type="primary",
                    key=f"confirm_delete_analysis_{selected_history_id}",
                ):
                    try:
                        deleted = delete_analysis(selected_history_id)
                    except sqlite3.Error:
                        st.error(
                            "This analysis could not be deleted because the database "
                            "operation failed. No partial deletion was committed."
                        )
                    else:
                        st.session_state.pop("history_table", None)
                        if deleted:
                            st.success("Analysis and associated results deleted.")
                        else:
                            st.info("This analysis was already deleted or no longer exists.")
                        st.rerun()
    else:
        st.info("Completed analyses will appear here.")
