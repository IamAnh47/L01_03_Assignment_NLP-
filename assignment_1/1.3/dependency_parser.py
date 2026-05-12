"""
Assignment 1 - Task 1.3: Dependency Analysis

Input : output/clauses.txt
Output: output/dependency.json or output/dependency.conllu

This module parses each clause independently and extracts, for every token:
    - token text
    - syntactic head
    - dependency relation, e.g. ROOT, nsubj, dobj/obj, advcl

Recommended parser:
    spaCy English pipeline with dependency parser, e.g. en_core_web_md or en_core_web_sm.

Run examples:
    python dependency_parser.py --input output/clauses.txt --output output/dependency.json
    python dependency_parser.py --input output/clauses.txt --output output/dependency.conllu --format conllu
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


DEFAULT_MODEL_CANDIDATES = [
    "en_core_web_md",  # consistent with the existing setup_models.py
    "en_core_web_sm",
]


def load_spacy_model(model_name: Optional[str] = None):
    """
    Load a spaCy English model that contains a dependency parser.

    If model_name is omitted, the function tries en_core_web_md first,
    then en_core_web_sm. This makes the script compatible with both the
    existing project setup and lighter local environments.
    """
    try:
        import spacy
    except ImportError as exc:
        raise ImportError(
            "spaCy is not installed. Install it with: pip install spacy"
        ) from exc

    candidates = [model_name] if model_name else DEFAULT_MODEL_CANDIDATES
    last_error = None

    for candidate in candidates:
        if not candidate:
            continue
        try:
            logger.info("Loading spaCy model: %s", candidate)
            nlp = spacy.load(candidate)
        except Exception as exc:  # model not installed or cannot be loaded
            last_error = exc
            logger.warning("Cannot load model '%s': %s", candidate, exc)
            continue

        if "parser" not in nlp.pipe_names:
            raise ValueError(
                f"Model '{candidate}' does not contain a dependency parser. "
                "Please use a full spaCy English model such as en_core_web_sm or en_core_web_md."
            )

        logger.info("Loaded pipeline: %s", nlp.pipe_names)
        return nlp

    raise RuntimeError(
        "No usable spaCy English model found. Run one of these commands:\n"
        "  python -m spacy download en_core_web_md\n"
        "or\n"
        "  python -m spacy download en_core_web_sm\n"
        f"\nLast error: {last_error}"
    )


def read_clauses(input_path: str | Path) -> List[str]:
    """Read clauses from a plain-text file, one clause per line."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    clauses = [line.strip() for line in input_path.read_text(encoding="utf-8").splitlines()]
    clauses = [clause for clause in clauses if clause]

    if not clauses:
        raise ValueError(f"Input file is empty: {input_path}")

    logger.info("Read %d clauses from %s", len(clauses), input_path)
    return clauses


def token_to_record(token) -> Dict[str, object]:
    """
    Convert a spaCy token into a dependency record.

    spaCy token.i is zero-based within the Doc. The assignment format is easier
    to inspect with one-based indices, so token_id/head_id use one-based indexing.
    head_id = 0 means ROOT.
    """
    token_id = token.i + 1
    is_root = token.head == token
    head_id = 0 if is_root else token.head.i + 1
    head_text = "ROOT" if is_root else token.head.text

    dep = "root" if token.dep_.upper() == "ROOT" else token.dep_

    return {
        "id": token_id,
        "token": token.text,
        "lemma": token.lemma_,
        "pos": token.pos_,
        "tag": token.tag_,
        "head_id": head_id,
        "head": head_text,
        "dep": dep,
    }


def extract_syntactic_roles(doc) -> Dict[str, object]:
    """
    Extract simple syntactic roles:
        - subjects
        - predicate
        - objects

    This is a lightweight heuristic layer built on top of dependency parsing.
    """

    root = next((token for token in doc if token.dep_ == "ROOT"), None)

    if root is None:
        return {
            "subjects": [],
            "predicate": None,
            "objects": [],
        }

    # -------------------------
    # SUBJECTS
    # -------------------------
    subjects = []

    for token in doc:
        if token.dep_ in {"nsubj", "nsubjpass", "csubj", "expl"}:
            subject_span = " ".join(
                t.text for t in token.subtree
            )
            subjects.append(subject_span)

    # -------------------------
    # OBJECTS
    # -------------------------
    objects = []

    for token in doc:
        if token.dep_ in {"dobj", "obj", "pobj", "attr", "oprd"}:
            object_span = " ".join(
                t.text for t in token.subtree
            )
            objects.append(object_span)

    # -------------------------
    # PREDICATE
    # -------------------------
    subject_token_ids = set()
    object_token_ids = set()

    for token in doc:
        if token.dep_ in {"nsubj", "nsubjpass", "csubj", "expl"}:
            subject_token_ids.update(t.i for t in token.subtree)

    for token in doc:
        if token.dep_ in {"dobj", "obj", "pobj", "attr", "oprd"}:
            object_token_ids.update(t.i for t in token.subtree)

    predicate_tokens = []

    for token in root.subtree:
        if token.i in subject_token_ids:
            continue

        if token.i in object_token_ids:
            continue

        if token.is_punct:
            continue

        predicate_tokens.append(token)

    predicate_tokens = sorted(predicate_tokens, key=lambda t: t.i)

    predicate = " ".join(t.text for t in predicate_tokens)

    return {
        "subjects": subjects,
        "predicate": predicate,
        "objects": objects,
    }


def parse_clause(clause: str, nlp) -> Dict[str, object]:
    """Parse one clause independently and return dependency information."""
    doc = nlp(clause)

    # clauses.txt should already contain one clause per line, but spaCy can still split it into multiple sentences for noisy contract text. We keep all tokens together under the original clause while preserving sentence spans.
    tokens = [token_to_record(token) for token in doc if not token.is_space]

    sentence_spans = []
    for sent in doc.sents:
        sentence_spans.append({
            "start_token_id": sent.start + 1,
            "end_token_id": sent.end,
            "text": sent.text,
        })

    return {
        "clause": clause,
        "sentences": sentence_spans,
        "tokens": tokens,
        "roles": extract_syntactic_roles(doc),
    }


def parse_clauses(clauses: List[str], nlp) -> List[Dict[str, object]]:
    """Parse all clauses."""
    results = []
    total = len(clauses)

    for idx, clause in enumerate(clauses, start=1):
        if idx % 50 == 0 or idx == 1 or idx == total:
            logger.info("Parsing clause %d/%d", idx, total)
        try:
            item = parse_clause(clause, nlp)
        except Exception as exc:
            logger.warning("Failed to parse clause %d. Keeping error record. Error: %s", idx, exc)
            item = {
                "clause": clause,
                "sentences": [],
                "tokens": [],
                "roles": {"subjects": [], "predicate": None, "objects": []},
                "error": str(exc),
            }
        results.append(item)

    return results


def write_json(results: List[Dict[str, object]], output_path: str | Path) -> None:
    """Write dependency output to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote JSON output to %s", output_path)


def run_dependency_analysis(
    input_path: str | Path = "output/clauses.txt",
    output_path: str | Path = "output/dependency.json",
    model_name: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Main pipeline for Task 1.3."""
    clauses = read_clauses(input_path)
    nlp = load_spacy_model(model_name)
    results = parse_clauses(clauses, nlp)

    write_json(results, output_path)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Task 1.3 - Dependency Analysis for contract clauses"
    )
    parser.add_argument(
        "--input",
        default="output/clauses.txt",
        help="Input file generated by Task 1.1, one clause per line.",
    )
    parser.add_argument(
        "--output",
        default="output/dependency.json",
        help="Output file path.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="spaCy model name. Default: try en_core_web_md, then en_core_web_sm.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    run_dependency_analysis(
        input_path=args.input,
        output_path=args.output,
        model_name=args.model,
    )


if __name__ == "__main__":
    main()
