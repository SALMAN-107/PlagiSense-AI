"""Orchestrate document processing, candidate retrieval, and similarity analysis."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from src.classifier import load_model_bundle, predict_similarity_type
from src.evaluation import summarize_analysis
from src.exact_matching import find_exact_match
from src.minhash_lsh import build_lsh_index, retrieve_candidates
from src.preprocessing import clean_text, split_sentences
from src.semantic_detection import DEFAULT_SBERT_MODEL, FEATURE_COLUMNS, extract_pair_features
from src.similarity import compute_tfidf_cosine_batch, compute_word_ngram_similarity

_MAX_EXHAUSTIVE_PASSAGES = 200
_MAX_CANDIDATES_PER_SENTENCE = 40
_NEAR_WORD_NGRAM_THRESHOLD = 0.55
_NEAR_TFIDF_THRESHOLD = 0.72
_PARAPHRASE_SEMANTIC_THRESHOLD = 0.65

ProgressCallback = Callable[[float, str], None]


def load_available_models(models_dir: Path | str | None = None) -> dict[str, Any]:
    """Load available trained model bundles; missing bundles remain optional."""
    root = Path(models_dir) if models_dir else Path(__file__).resolve().parents[1] / "models"
    bundles: dict[str, Any] = {}
    for name in ("plagiarism_classifier", "paraphrase_classifier"):
        bundle_path = root / f"{name}_bundle.joblib"
        if bundle_path.exists():
            try:
                bundle = load_model_bundle(bundle_path)
            except (OSError, EOFError, ImportError, AttributeError, KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Could not load trained model bundle {bundle_path.name}: {exc}"
                ) from exc
            required_keys = {"pipeline", "tfidf_vectorizer", "label_encoder", "config"}
            missing_keys = sorted(required_keys.difference(bundle))
            if missing_keys:
                raise RuntimeError(
                    f"Trained model bundle {bundle_path.name} is incomplete; "
                    f"missing keys: {', '.join(missing_keys)}"
                )
            bundles[name] = bundle
    return bundles


def _build_reference_passages(
    reference_documents: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    passages: dict[str, str] = {}
    passage_metadata: dict[str, dict[str, str]] = {}
    for document in reference_documents:
        reference_id = str(document.get("id", ""))
        name = str(document.get("filename", "Reference document"))
        content = str(document.get("content", ""))
        if not reference_id or not content.strip():
            continue
        # Segment before whitespace normalization so paragraph boundaries survive.
        sentences = split_sentences(content)
        if not sentences:
            sentences = [clean_text(content)]
        for index, sentence in enumerate(sentences):
            passage_id = f"{reference_id}::{index}"
            passages[passage_id] = sentence
            passage_metadata[passage_id] = {
                "reference_id": reference_id,
                "reference_name": name,
            }
    return passages, passage_metadata


def _candidate_ids(
    sentence: str,
    passages: Mapping[str, str],
    lsh_index: Any,
) -> tuple[list[dict[str, Any]], int]:
    retrieved = retrieve_candidates(
        sentence,
        lsh_index,
        top_k=_MAX_CANDIDATES_PER_SENTENCE,
        include_exact_jaccard=True,
    )
    retrieved_by_id = {str(candidate["doc_id"]): candidate for candidate in retrieved}
    lsh_hit_count = len(retrieved_by_id)
    selected = set(retrieved_by_id)
    if len(passages) <= _MAX_EXHAUSTIVE_PASSAGES:
        selected.update(passages)
    else:
        # Always add a lexical top-k shortlist, even when LSH returns some hits.
        # LSH is approximate: a few unrelated bucket hits must not suppress a
        # genuinely similar passage that was missed by the index.
        lexical_ranked = sorted(
            passages,
            key=lambda passage_id: (
                -compute_word_ngram_similarity(sentence, passages[passage_id]),
                passage_id,
            ),
        )
        selected.update(lexical_ranked[:_MAX_CANDIDATES_PER_SENTENCE])
    ranked = sorted(
        selected,
        key=lambda passage_id: (
            -compute_word_ngram_similarity(sentence, passages[passage_id]),
            passage_id,
        ),
    )[:_MAX_CANDIDATES_PER_SENTENCE]
    candidates = [
        {
            "passage_id": passage_id,
            "estimated_jaccard": retrieved_by_id.get(passage_id, {}).get(
                "estimated_jaccard"
            ),
            "exact_jaccard": retrieved_by_id.get(passage_id, {}).get("exact_jaccard"),
        }
        for passage_id in ranked
    ]
    return candidates, lsh_hit_count


def _prediction_is_positive(
    prediction: Mapping[str, Any] | None,
    positive_labels: set[str],
    probability_key: str,
) -> bool:
    if prediction is None:
        return False
    label = str(prediction.get("prediction", "")).casefold()
    probability = prediction.get(probability_key)
    return label in positive_labels or (
        probability is not None and float(probability) >= 0.5
    )


def _category_for_pair(
    features: Mapping[str, Any],
    exact_match: Mapping[str, Any],
    plagiarism_prediction: Mapping[str, Any] | None,
    paraphrase_prediction: Mapping[str, Any] | None,
) -> str:
    if exact_match["is_exact_match"]:
        return "exact match"

    word_similarity = float(features["word_ngram_similarity"])
    tfidf_similarity = float(features["tfidf_cosine_similarity"])
    semantic_similarity = float(features["sbert_similarity"])
    plagiarism_flag = _prediction_is_positive(
        plagiarism_prediction, {"plagiarism", "positive", "1"}, "plagiarism_probability"
    )
    paraphrase_flag = _prediction_is_positive(
        paraphrase_prediction, {"paraphrase", "positive", "1"}, "paraphrase_probability"
    )

    if (
        word_similarity >= _NEAR_WORD_NGRAM_THRESHOLD
        or tfidf_similarity >= _NEAR_TFIDF_THRESHOLD
    ):
        return "near-duplicate match"
    if (
        semantic_similarity >= _PARAPHRASE_SEMANTIC_THRESHOLD
        and word_similarity < _NEAR_WORD_NGRAM_THRESHOLD
    ) or (
        paraphrase_flag
        and semantic_similarity >= 0.55
        and word_similarity < _NEAR_WORD_NGRAM_THRESHOLD
    ):
        return "potential paraphrase"
    if plagiarism_flag:
        return "model-flagged similarity"
    return "no significant match"


def analyze_essay(
    essay_text: str,
    reference_documents: Sequence[Mapping[str, Any]],
    *,
    model_bundles: Mapping[str, Mapping[str, Any]] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Analyze essay sentences against reference text and return structured match results.

    Similarity categories use explicit per-measure cutoffs; the document-level indicator
    is suspicious-text coverage, not an average of model scores.
    """
    analysis_start = time.perf_counter()
    # Sentence segmentation must receive the original line breaks. clean_text()
    # intentionally collapses whitespace and is therefore only used afterward.
    source_text = str(essay_text).replace("\x00", " ")
    sentences = split_sentences(source_text)
    normalized_essay = clean_text(source_text)
    if not normalized_essay or not sentences:
        raise ValueError("The essay contains no extractable text.")
    if not reference_documents:
        raise ValueError("Add at least one reference document before analysis.")
    passages, passage_metadata = _build_reference_passages(reference_documents)
    if not passages:
        raise ValueError("The reference library contains no extractable text.")

    bundles = dict(model_bundles) if model_bundles is not None else load_available_models()
    plagiarism_bundle = bundles.get("plagiarism_classifier")
    paraphrase_bundle = bundles.get("paraphrase_classifier")

    def report_progress(fraction: float, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(fraction, stage)

    report_progress(0.08, "Building the MinHash/LSH reference index")
    index = build_lsh_index(
        passages,
        threshold=0.2,
        num_perm=128,
        k=2,
        lowercase=True,
        strip_punctuation=True,
    )

    pair_rows: list[dict[str, Any]] = []
    total_lsh_candidates = 0
    for sentence_index, sentence in enumerate(sentences):
        cands, lsh_hits = _candidate_ids(sentence, passages, index)
        total_lsh_candidates += lsh_hits
        for candidate in cands:
            passage_id = candidate["passage_id"]
            pair_rows.append(
                {
                    "sentence_index": sentence_index,
                    "submitted_sentence": sentence,
                    "passage_id": passage_id,
                    "reference_text": passages[passage_id],
                    "minhash_estimated_jaccard": candidate["estimated_jaccard"],
                    "minhash_exact_jaccard": candidate["exact_jaccard"],
                }
            )
        if sentence_index % 20 == 0:
            report_progress(
                0.1 + 0.25 * (sentence_index + 1) / max(len(sentences), 1),
                "Retrieving candidate passages",
            )

    n_sentences = max(len(sentences), 1)
    n_passages = max(len(passages), 1)
    avg_lsh_candidates = total_lsh_candidates / n_sentences
    lsh_reduction_pct = max(0.0, 100.0 * (1.0 - (avg_lsh_candidates / n_passages)))
    retrieval_stats = {
        "total_reference_passages": len(passages),
        "total_lsh_candidates": total_lsh_candidates,
        "avg_lsh_candidates_per_sentence": round(avg_lsh_candidates, 2),
        "lsh_candidate_reduction_pct": round(lsh_reduction_pct, 2),
        "evaluated_pairs": len(pair_rows),
        "lsh_index_build_time_sec": round(float(index.build_time_sec), 4),
    }

    if not pair_rows:
        results = [
            {
                "sentence_index": idx,
                "submitted_sentence": sentence,
                "matched_passage": "",
                "reference_id": None,
                "reference_name": None,
                "category": "no significant match",
                "similarity_measurements": {
                    "word_ngram_similarity": 0.0,
                    "char_ngram_similarity": 0.0,
                    "tfidf_cosine_similarity": 0.0,
                    "sbert_similarity": 0.0,
                    "exact_match_indicator": 0.0,
                },
                "classifier_predictions": {},
            }
            for idx, sentence in enumerate(sentences)
        ]
        elapsed_sec = round(time.perf_counter() - analysis_start, 3)
        return {
            "sentences": results,
            "summary": summarize_analysis(results, normalized_essay),
            "reference_document_count": len(reference_documents),
            "candidate_passage_count": len(passages),
            "retrieval_stats": retrieval_stats,
            "processing_time_sec": elapsed_sec,
            "classifier_availability": {
                "plagiarism_classifier": plagiarism_bundle is not None,
                "paraphrase_classifier": paraphrase_bundle is not None,
            },
        }

    pairs = [
        (row["submitted_sentence"], row["reference_text"]) for row in pair_rows
    ]
    report_progress(0.4, "Calculating lexical and Sentence-BERT similarities")

    vectorizers = {
        "plagiarism_classifier": (
            plagiarism_bundle.get("tfidf_vectorizer") if plagiarism_bundle else None
        ),
        "paraphrase_classifier": (
            paraphrase_bundle.get("tfidf_vectorizer") if paraphrase_bundle else None
        ),
    }

    display_bundle = plagiarism_bundle or paraphrase_bundle
    display_vectorizer = (
        vectorizers["plagiarism_classifier"]
        if vectorizers["plagiarism_classifier"] is not None
        else vectorizers["paraphrase_classifier"]
    )
    # Compute shared SBERT + lexical + exact features once to avoid duplicate SBERT encodes
    base_features = extract_pair_features(
        pairs,
        vectorizer=display_vectorizer,
        sbert_model_name=str(
            (display_bundle or {}).get("config", {}).get(
                "sbert_model_name", DEFAULT_SBERT_MODEL
            )
        ),
    )
    texts_a = [pair[0] for pair in pairs]
    texts_b = [pair[1] for pair in pairs]

    feature_frames: dict[str, pd.DataFrame] = {"display": base_features}
    for key, bundle in (
        ("plagiarism_classifier", plagiarism_bundle),
        ("paraphrase_classifier", paraphrase_bundle),
    ):
        if bundle is None:
            continue
        vec = vectorizers[key]
        if vec is display_vectorizer:
            feature_frames[key] = base_features
        else:
            bundle_frame = base_features.copy()
            bundle_frame["tfidf_cosine_similarity"] = compute_tfidf_cosine_batch(
                texts_a, texts_b, vectorizer=vec
            )
            feature_frames[key] = bundle_frame[FEATURE_COLUMNS]

    predictions: dict[str, list[dict[str, Any] | None]] = {}
    for key, bundle in (
        ("plagiarism_classifier", plagiarism_bundle),
        ("paraphrase_classifier", paraphrase_bundle),
    ):
        if bundle is None:
            predictions[key] = [None] * len(pair_rows)
            continue
        model_predictions = predict_similarity_type(
            feature_frames[key],
            model_bundle=bundle,
        )
        if isinstance(model_predictions, dict):
            model_predictions = [model_predictions]
        predictions[key] = list(model_predictions)

    report_progress(0.78, "Classifying and selecting the strongest source per sentence")
    best_by_sentence: dict[int, tuple[tuple[int, float], dict[str, Any]]] = {}
    category_priority = {
        "exact match": 3,
        "near-duplicate match": 2,
        "potential paraphrase": 1,
        "model-flagged similarity": 1,
        "no significant match": 0,
    }

    for pair_index, row in enumerate(pair_rows):
        feature_row = feature_frames["display"].iloc[pair_index].to_dict()
        measurements: dict[str, float] = {
            str(key): float(value) for key, value in feature_row.items()
        }
        for key in ("minhash_estimated_jaccard", "minhash_exact_jaccard"):
            if row[key] is not None:
                measurements[key] = float(row[key])
        exact_result = find_exact_match(
            row["submitted_sentence"], row["reference_text"]
        )
        if exact_result["is_exact_match"]:
            measurements["exact_match_indicator"] = 1.0
        classifier_predictions = {
            key: predictions[key][pair_index]
            for key in predictions
            if predictions[key][pair_index] is not None
        }
        category = _category_for_pair(
            measurements,
            exact_result,
            classifier_predictions.get("plagiarism_classifier"),
            classifier_predictions.get("paraphrase_classifier"),
        )
        metadata = passage_metadata[row["passage_id"]]
        match = {
            "sentence_index": row["sentence_index"],
            "submitted_sentence": row["submitted_sentence"],
            "matched_passage": (
                exact_result["matched_passage"]
                if exact_result["is_exact_match"]
                else row["reference_text"]
            ),
            "reference_id": metadata["reference_id"],
            "reference_name": metadata["reference_name"],
            "category": category,
            "similarity_measurements": measurements,
            "classifier_predictions": classifier_predictions,
        }
        lexical_strength = max(
            measurements["word_ngram_similarity"],
            measurements["tfidf_cosine_similarity"],
        )
        strength = (
            category_priority[category],
            measurements["sbert_similarity"]
            if category == "potential paraphrase"
            else lexical_strength,
        )
        current = best_by_sentence.get(row["sentence_index"])
        if current is None or strength > current[0]:
            best_by_sentence[row["sentence_index"]] = (strength, match)

    results = [
        best_by_sentence.get(index, ((0, 0.0), {
            "sentence_index": index,
            "submitted_sentence": sentence,
            "matched_passage": "",
            "reference_id": None,
            "reference_name": None,
            "category": "no significant match",
            "similarity_measurements": {
                "word_ngram_similarity": 0.0,
                "char_ngram_similarity": 0.0,
                "tfidf_cosine_similarity": 0.0,
                "sbert_similarity": 0.0,
                "exact_match_indicator": 0.0,
            },
            "classifier_predictions": {},
        }))[1]
        for index, sentence in enumerate(sentences)
    ]
    report_progress(1.0, "Analysis complete")
    elapsed_sec = round(time.perf_counter() - analysis_start, 3)
    return {
        "sentences": results,
        "summary": summarize_analysis(results, normalized_essay),
        "reference_document_count": len(reference_documents),
        "candidate_passage_count": len(passages),
        "retrieval_stats": retrieval_stats,
        "processing_time_sec": elapsed_sec,
        "classifier_availability": {
            "plagiarism_classifier": plagiarism_bundle is not None,
            "paraphrase_classifier": paraphrase_bundle is not None,
        },
    }
