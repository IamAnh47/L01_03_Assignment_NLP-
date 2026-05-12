"""
Assignment 2 – Task 2.2: Semantic Role Labelling (SRL)

Approach: Rule-based extraction over spaCy dependency parse tree
Model   : en_core_web_md  (already installed by setup_models.py from Task 1)

Role schema (assignment specification):
    Agent      – entity performing the action       (syntactic subject)
    Predicate  – main verb / verb phrase            (ROOT + auxiliaries + negation)
    Theme      – entity the action is applied to    (direct object)
    Recipient  – entity that receives the result    (indirect object or "to/for NP")
    Time       – temporal adverbial                 (before / after / within / by …)
    Condition  – conditional adverbial clause       (if / unless / when / provided …)

Passive construction handling:
    Active  : nsubj      → Agent,  dobj/obj    → Theme
    Passive : nsubjpass  → Theme,  "by"-phrase → Agent

Input:
    output/clauses.txt      – one clause per line  (Task 1.1 output)
    output/ner_results.json – NER entities per clause (Task 2.1 output, optional)

Output:
    output/srl_results.json – list of SRL frames, one dict per clause
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

# Dependency labels for grammatical subject
SUBJECT_DEPS = {"nsubj", "csubj"}

# Dependency labels for passive subject (becomes Theme, not Agent)
PASSIVE_SUBJECT_DEPS = {"nsubjpass", "csubjpass"}

# Dependency labels for direct object → Theme
OBJECT_DEPS = {"dobj", "obj", "oprd"}

# Dependency labels for indirect object → Recipient
INDIRECT_OBJECT_DEPS = {"iobj", "dative"}

# Prepositions that introduce the Agent in passive constructions
PASSIVE_AGENT_PREPS = {"by"}

# Prepositions that introduce Recipient phrases ("deliver X to Y", "grant X to Y")
RECIPIENT_PREPS = {"to", "for"}

# Prepositions that introduce temporal phrases → Time
TEMPORAL_PREPS = {
    "before", "after", "within", "by", "on", "until", "during",
    "upon", "at", "from", "no later than", "following",
}

# Subordinating conjunctions that mark conditional clauses → Condition
# NOTE: "provided" excluded — matches past participle "provided by" (false positive).
# "except" excluded for same reason. Keep only unambiguous conditional markers.
CONDITIONAL_MARKERS = {
    "if", "unless", "when", "whenever",
    "in the event", "only if", "whether",
}

# Auxiliary/modal dependency labels (included in the predicate string)
AUX_DEPS = {"aux", "auxpass"}

# ── spaCy lazy loader ─────────────────────────────────────────────────────────

_nlp = None


def _get_nlp():
    """
    Load spaCy pipeline (en_core_web_md).
    Model is cached after the first call.
    en_core_web_md is installed by setup_models.py (Task 1).
    """
    global _nlp
    if _nlp is not None:
        return _nlp

    try:
        import spacy  # noqa: PLC0415
    except ImportError:
        logger.error(
            "spaCy not found.\n"
            "Run:  pip install spacy\n"
            "Then: python -m spacy download en_core_web_md"
        )
        raise

    logger.info("Loading spaCy model 'en_core_web_md' …")
    _nlp = spacy.load("en_core_web_md")
    logger.info("Pipeline ready: %s", _nlp.pipe_names)
    return _nlp


# ── Span helpers ──────────────────────────────────────────────────────────────

def _subtree_text(token) -> str:
    """Return the whitespace-joined surface form of a token's full subtree."""
    return " ".join(t.text for t in token.subtree).strip()


def _clean_span(text: str, max_len: int = 150) -> str:
    """
    Collapse internal whitespace and truncate very long spans.
    Truncation breaks at the last word boundary before max_len.
    """
    text = " ".join(text.split())
    if len(text) > max_len:
        text = text[:max_len].rsplit(" ", 1)[0]
    return text


# ── Predicate builder ─────────────────────────────────────────────────────────

def _build_predicate(root) -> str:
    """
    Build a readable predicate string from the ROOT token.

    Includes (in left-to-right document order):
      - auxiliaries and passive auxiliaries (aux, auxpass)
      - negation (neg)
      - the ROOT verb itself

    Example:
      "shall not disclose"  → from ROOT=disclose, aux=shall, neg=not
      "may be terminated"   → from ROOT=terminated, aux=may, auxpass=be
    """
    pre_tokens = []   # tokens to the left of ROOT
    neg_tokens = []   # negation (may appear anywhere relative to ROOT)

    for child in root.children:
        if child.dep_ in AUX_DEPS and child.i < root.i:
            pre_tokens.append(child)
        elif child.dep_ == "neg":
            neg_tokens.append(child)

    # Sort auxiliaries by document position
    pre_tokens.sort(key=lambda t: t.i)

    parts = [t.text for t in pre_tokens]

    # Insert negation at its correct position
    for neg in neg_tokens:
        inserted = False
        for i, tok in enumerate(pre_tokens):
            if neg.i < tok.i:
                parts.insert(i, neg.text)
                inserted = True
                break
        if not inserted:
            parts.append(neg.text)

    parts.append(root.text)

    # Remove accidental duplicates while preserving order
    seen: set = set()
    result: List[str] = []
    for p in parts:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            result.append(p)

    return " ".join(result)


# ── Passive detection ─────────────────────────────────────────────────────────

def _is_passive(root) -> bool:
    """
    Return True if the ROOT verb is in a passive construction.
    Heuristic: presence of an auxpass child OR a nsubjpass child.
    """
    for child in root.children:
        if child.dep_ in {"auxpass", "nsubjpass", "csubjpass"}:
            return True
    return False


# ── Role-specific extractors ──────────────────────────────────────────────────

def _find_passive_agent(root) -> Optional[str]:
    """
    In a passive sentence, the Agent is expressed as a "by"-phrase.
    Pattern: ROOT → prep(by) → pobj(NP)

    Example: "governed by the laws of California"
               → prep.text = "by", pobj = "the laws of California"
    """
    for child in root.children:
        if child.dep_ == "prep" and child.text.lower() in PASSIVE_AGENT_PREPS:
            for pobj in child.children:
                if pobj.dep_ == "pobj":
                    return _clean_span(_subtree_text(pobj))
    return None


def _find_recipient(root) -> Optional[str]:
    """
    Find the Recipient of the action.

    Priority:
      1. Indirect object (iobj / dative dependency)
      2. Prepositional phrase with "to" or "for" attached to the ROOT,
         provided it is not a temporal phrase (e.g., "to May 1" would be rare).

    Example: "grant a license to i-Escrow"
               → prep.text = "to", pobj = "i-Escrow"
    """
    # 1. True indirect object
    for child in root.children:
        if child.dep_ in INDIRECT_OBJECT_DEPS:
            return _clean_span(_subtree_text(child))

    # 2. Prepositional "to/for" phrase attached directly to ROOT
    for child in root.children:
        if child.dep_ == "prep" and child.text.lower() in RECIPIENT_PREPS:
            for pobj in child.children:
                if pobj.dep_ == "pobj":
                    span = _clean_span(_subtree_text(pobj))
                    return span

    return None


def _find_time(root) -> Optional[str]:
    """
    Find temporal adverbial phrases attached to the ROOT verb.

    Checks:
      - prep children whose preposition text is in TEMPORAL_PREPS
      - advmod children that are inherently temporal adverbs

    Returns all time phrases joined by "; " if multiple exist.

    Example: "pay … within 30 days after execution"
               → "within 30 days after execution"
    """
    # Modals that should never start a Time span (parse artifact in "shall within X" order)
    _AUX_WORDS = {"shall", "will", "may", "must", "can", "could", "would", "should", "might"}

    def _strip_leading_aux(text: str) -> str:
        words = text.split()
        while words and words[0].lower() in _AUX_WORDS:
            words = words[1:]
        return " ".join(words)

    time_parts: List[str] = []

    for child in root.children:
        if child.dep_ == "prep" and child.text.lower() in TEMPORAL_PREPS:
            span = _strip_leading_aux(_clean_span(_subtree_text(child)))
            if span:
                time_parts.append(span)
        elif child.dep_ == "advmod":
            # Temporal adverbs like "thereafter", "immediately", "hereinafter"
            adv_lower = child.text.lower()
            if adv_lower in {
                "thereafter", "immediately", "simultaneously",
                "thereupon", "hereinafter", "previously",
            }:
                time_parts.append(child.text)

    return "; ".join(time_parts) if time_parts else None


def _find_condition(root) -> Optional[str]:
    """
    Find conditional adverbial clauses (advcl) attached to the ROOT.

    A clause is conditional if:
      - Its "mark" dependent is a word in CONDITIONAL_MARKERS, OR
      - The first token in its subtree is a conditional word.

    Example: "terminate … if either party commits a material breach"
               → advcl subtree = "if either party commits a material breach"
    """
    for child in root.children:
        if child.dep_ != "advcl":
            continue

        # Check "mark" child (the subordinating conjunction)
        for grandchild in child.children:
            if grandchild.dep_ == "mark" and grandchild.text.lower() in CONDITIONAL_MARKERS:
                return _clean_span(_subtree_text(child))

        # Fallback: check the first word of the subtree
        subtree_tokens = list(child.subtree)
        if subtree_tokens and subtree_tokens[0].text.lower() in CONDITIONAL_MARKERS:
            return _clean_span(_subtree_text(child))

    # Fallback: whole clause is a conditional fragment
    # e.g. "Unless otherwise specified." — ROOT=specified, mark child=Unless
    for child in root.children:
        if child.dep_ == "mark" and child.text.lower() in CONDITIONAL_MARKERS:
            return _clean_span(_subtree_text(root))

    return None


# ── Core SRL frame extractor ──────────────────────────────────────────────────

def extract_srl_frame(clause: str, nlp, ner_entities: List[Dict]) -> Dict:
    """
    Extract a single SRL frame for one clause.

    Algorithm:
      1. Parse clause with spaCy (dependency tree + POS tags).
      2. Locate the ROOT verb.
      3. Detect active vs. passive voice.
      4. Extract Agent, Theme, Recipient, Time, Condition.
      5. Build the predicate string.
      6. Return a structured dict.

    Only roles that are found are included in the "roles" dict —
    missing roles are omitted rather than set to null.

    Returns:
    {
        "clause"      : str,
        "predicate"   : str | None,
        "roles"       : { "Agent": str, "Theme": str, ... },
        "ner_entities": [ {"text": str, "label": str}, ... ]
    }
    """
    doc = nlp(clause)

    # ── 1. Find ROOT verb ─────────────────────────────────────────────────
    root = next((tok for tok in doc if tok.dep_ == "ROOT"), None)

    # Fallback: if ROOT is not a verb (e.g., a clause title), try the first verb
    if root is None or root.pos_ not in {"VERB", "AUX"}:
        root = next(
            (tok for tok in doc if tok.pos_ in {"VERB", "AUX"}),
            root,  # keep original root even if it is a noun, for partial extraction
        )

    if root is None:
        # Unparseable clause (e.g., a pure noun phrase title)
        return {
            "clause": clause,
            "predicate": None,
            "roles": {},
            "ner_entities": ner_entities,
        }

    # ── 2. Build predicate string ─────────────────────────────────────────
    predicate = _build_predicate(root)

    # ── 3. Detect passive voice ───────────────────────────────────────────
    passive = _is_passive(root)

    roles: Dict[str, str] = {}

    # ── 4a. Agent ─────────────────────────────────────────────────────────
    if passive:
        # In passive: "by"-phrase carries the Agent
        agent = _find_passive_agent(root)
        if agent:
            roles["Agent"] = agent
    else:
        # In active: nsubj / csubj is the Agent
        for tok in doc:
            if tok.dep_ in SUBJECT_DEPS and tok.head == root:
                roles["Agent"] = _clean_span(_subtree_text(tok))
                break

    # ── 4b. Theme ─────────────────────────────────────────────────────────
    if passive:
        # In passive: nsubjpass is the Theme (entity acted upon)
        for tok in doc:
            if tok.dep_ in PASSIVE_SUBJECT_DEPS and tok.head == root:
                roles["Theme"] = _clean_span(_subtree_text(tok))
                break
    else:
        # In active: dobj / obj is the Theme
        for tok in doc:
            if tok.dep_ in OBJECT_DEPS and tok.head == root:
                roles["Theme"] = _clean_span(_subtree_text(tok))
                break

    # ── 4c. Recipient ─────────────────────────────────────────────────────
    recipient = _find_recipient(root)
    if recipient and recipient != roles.get("Theme"):
        roles["Recipient"] = recipient

    # ── 4d. Time ──────────────────────────────────────────────────────────
    time_str = _find_time(root)
    if time_str:
        roles["Time"] = time_str

    # ── 4e. Condition ─────────────────────────────────────────────────────
    condition = _find_condition(root)
    if condition:
        roles["Condition"] = condition

    return {
        "clause": clause,
        "predicate": predicate,
        "roles": roles,
        "ner_entities": ner_entities,
    }


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_srl_pipeline(
    clauses_path: str,
    ner_path: str,
    output_path: str,
) -> List[Dict]:
    """
    End-to-end SRL pipeline:

      1. Read clauses.txt  (one clause per line)
      2. Read ner_results.json  (entity spans per clause, from Task 2.1)
      3. For each clause: dependency parse → SRL frame extraction
      4. Write srl_results.json

    Args:
        clauses_path : path to output/clauses.txt
        ner_path     : path to output/ner_results.json
        output_path  : path to output/srl_results.json
    Returns:
        List of SRL frame dicts (one per clause)
    """
    clauses_path = Path(clauses_path)
    ner_path = Path(ner_path)
    output_path = Path(output_path)

    # ── Read clauses ──────────────────────────────────────────────────────
    if not clauses_path.exists():
        raise FileNotFoundError(f"Clauses file not found: {clauses_path}")

    clauses = [
        line.strip()
        for line in clauses_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    logger.info("Loaded %d clauses from %s", len(clauses), clauses_path)

    # ── Load NER results (optional enrichment) ────────────────────────────
    # Maps clause text → list of entity dicts from Task 2.1
    ner_lookup: Dict[str, List[Dict]] = {}
    if ner_path.exists():
        with ner_path.open(encoding="utf-8") as fh:
            ner_data = json.load(fh)
        ner_lookup = {item["clause"]: item.get("entities", []) for item in ner_data}
        logger.info("Loaded NER data for %d clauses from %s", len(ner_lookup), ner_path)
    else:
        logger.warning(
            "NER file not found at %s — proceeding without entity enrichment.", ner_path
        )

    # ── Load spaCy model ──────────────────────────────────────────────────
    nlp = _get_nlp()

    # ── Extract SRL frames ────────────────────────────────────────────────
    results: List[Dict] = []
    for idx, clause in enumerate(clauses, 1):
        logger.debug("[%d/%d] %s …", idx, len(clauses), clause[:80])
        entities = ner_lookup.get(clause, [])
        try:
            frame = extract_srl_frame(clause, nlp, entities)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error on clause %d: %s — returning empty frame.", idx, exc)
            frame = {
                "clause": clause,
                "predicate": None,
                "roles": {},
                "ner_entities": entities,
            }
        results.append(frame)

    logger.info("SRL extraction complete: %d clauses processed.", len(results))

    # ── Write output ──────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    logger.info("✅ Results saved to: %s", output_path)
    return results


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Task 2.2 – Semantic Role Labelling for legal contract clauses"
    )
    parser.add_argument(
        "--input",
        default="input/clauses.txt",
        help="Input clauses file (default: input/clauses.txt)",
    )
    parser.add_argument(
        "--ner-input",
        default="output/ner_results.json",
        help="NER results from Task 2.1 (default: output/ner_results.json)",
    )
    parser.add_argument(
        "--output",
        default="output/srl_results.json",
        help="Output SRL JSON file (default: output/srl_results.json)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    results = run_srl_pipeline(
        clauses_path=args.input,
        ner_path=args.ner_input,
        output_path=args.output,
    )

    # ── Print summary ─────────────────────────────────────────────────────
    with_predicate = sum(1 for r in results if r["predicate"] is not None)
    role_counts = Counter(
        role
        for r in results
        for role in r["roles"]
    )

    print(f"\n{'=' * 60}")
    print(f"SRL SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total clauses processed : {len(results)}")
    print(f"  Clauses with predicate  : {with_predicate}")
    print(f"\n  Role distribution:")
    for role in ["Agent", "Theme", "Recipient", "Time", "Condition"]:
        count = role_counts.get(role, 0)
        bar = "█" * (count * 30 // max(role_counts.values(), default=1) + 1)
        print(f"    {role:<12}: {count:>4}  {bar}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
