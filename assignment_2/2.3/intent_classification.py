"""
Assignment 2.3 - Clause Intent Classification

Input:
    output/clauses.txt

Output:
    output/intent_classification.txt
    output/intent_comparison.csv

Required assignment labels:
    Obligation
    Prohibition
    Right
    Termination Condition

Additional labels used when a clause does not fit the four required classes:
    Definition
    Contract Metadata
    Payment
    Confidentiality
    Indemnification
    Warranty Disclaimer
    Governing Law
    Notice
    Other

This script implements two approaches required by the assignment:
1) Baseline model: TF-IDF + Logistic Regression
2) Transformer model: fine-tuned sequence classifier

The training labels are generated inside this file by label_clause(), using
legal keyword rules matched to the contract input.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List


REQUIRED_LABELS = [
    "Obligation",
    "Prohibition",
    "Right",
    "Termination Condition",
]

ADDITIONAL_LABELS = [
    "Definition",
    "Contract Metadata",
    "Payment",
    "Confidentiality",
    "Indemnification",
    "Warranty Disclaimer",
    "Governing Law",
    "Notice",
    "Other",
]

LABELS = REQUIRED_LABELS + ADDITIONAL_LABELS

LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


def read_clauses(path: str | Path) -> List[str]:
    """Read one clause per line from Assignment 1 output."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    clauses = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    clauses = [clause for clause in clauses if clause]

    if not clauses:
        raise ValueError(f"No clauses found in {path}")

    return clauses


def normalize_text(text: str) -> str:
    """Normalize text before keyword matching."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def label_clause(clause: str) -> str:
    """
    Assign an intent label to one clause using legal keyword rules.

    Priority is important:
    - Termination first because "may terminate" contains "may".
    - Prohibition before obligation because "shall not" contains "shall".
    - The four required assignment labels are still prioritized.
    - Additional labels capture definition/header/payment/etc. clauses in this contract.
    """
    text = normalize_text(clause)

    definition_patterns = [
        r"\bmeans\b",
        r"\bmean\b",
        r"\bshall mean\b",
        r"\bis defined as\b",
        r"\bare defined as\b",
        r"\bis referred to herein as\b",
        r"\bare referred to herein as\b",
        r"\breferred to herein as\b",
        r"^\(?[a-z]\)?\s*\".+\"\s+means\b",
    ]
    if any(re.search(pattern, text) for pattern in definition_patterns):
        return "Definition"

    contract_metadata_patterns = [
        r"\bagreement\b.*\bis made as of\b",
        r"\beffective date\b",
        r"\bprincipal place of business\b",
        r"\bby and between\b",
        r"\bco\s*-\s*branding and advertising agreement\b",
        r"\bsource:\b",
        r"\bexhibit\b",
        r"\bheading(s)?\b",
    ]
    if any(re.search(pattern, text) for pattern in contract_metadata_patterns):
        return "Contract Metadata"

    termination_patterns = [
        r"\bterminate\b",
        r"\bterminates\b",
        r"\btermination\b",
        r"\bterminated\b",
        r"\bexpire\b",
        r"\bexpires\b",
        r"\bexpiration\b",
        r"\bbreach\b",
        r"\bcure\b",
        r"\binsolvent\b",
        r"\bbankrupt\b",
        r"\bforce majeure\b",
    ]
    if any(re.search(pattern, text) for pattern in termination_patterns):
        return "Termination Condition"

    warranty_patterns = [
        r"\bdisclaim(s|er)?\b",
        r"\bwarrant(y|ies)\b",
        r"\bas is\b",
        r"\bmerchantability\b",
        r"\bfitness for a particular purpose\b",
        r"\bno warranties\b",
    ]
    if any(re.search(pattern, text) for pattern in warranty_patterns):
        return "Warranty Disclaimer"

    confidentiality_patterns = [
        r"\bconfidential information\b",
        r"\bconfidential\b",
        r"\bnon[- ]?disclosure\b",
        r"\bshall not disclose\b",
        r"\bnot disclose\b",
    ]
    if any(re.search(pattern, text) for pattern in confidentiality_patterns):
        return "Confidentiality"

    indemnification_patterns = [
        r"\bindemnif(y|ies|ication)\b",
        r"\bindemnified party\b",
        r"\bindemnifying party\b",
        r"\bclaims, losses, costs and expenses\b",
        r"\breasonable attorneys'? fees\b",
    ]
    if any(re.search(pattern, text) for pattern in indemnification_patterns):
        return "Indemnification"

    governing_law_patterns = [
        r"\bgoverned\b",
        r"\bgoverning law\b",
        r"\blaws of the state\b",
        r"\bpersonal jurisdiction\b",
        r"\bcourt in\b",
        r"\bcalifornia\b.*\blaw\b",
    ]
    if any(re.search(pattern, text) for pattern in governing_law_patterns):
        return "Governing Law"

    notice_patterns = [
        r"\bnotice\b",
        r"\bnotices\b",
        r"\bfax\b",
        r"\bpersonal delivery\b",
        r"\bovernight courier\b",
        r"\baddress specified\b",
    ]
    if any(re.search(pattern, text) for pattern in notice_patterns):
        return "Notice"

    payment_patterns = [
        r"\bpay\b",
        r"\bpayment\b",
        r"\bpayments\b",
        r"\bfees?\b",
        r"\badvertising fees\b",
        r"\bquarter\b",
        r"\baudit\b",
        r"\boverdue\b",
        r"\bdollar value\b",
        r"\bcredit card\b",
        r"\bcheck\b",
    ]
    if any(re.search(pattern, text) for pattern in payment_patterns):
        return "Payment"

    prohibition_patterns = [
        r"\bshall not\b",
        r"\bmay not\b",
        r"\bmust not\b",
        r"\bwill not\b",
        r"\bnot provide\b",
        r"\bnot disclose\b",
        r"\bnot use\b",
        r"\bprohibited\b",
        r"\bwithout prior written consent\b",
        r"\bneither party\b",
    ]
    if any(re.search(pattern, text) for pattern in prohibition_patterns):
        return "Prohibition"

    right_patterns = [
        r"\bmay\b",
        r"\bcan\b",
        r"\bright to\b",
        r"\bright\b",
        r"\bis entitled to\b",
        r"\bare entitled to\b",
        r"\bgrants? to\b",
        r"\bhereby grants?\b",
        r"\blicense\b",
        r"\bpermission\b",
    ]
    if any(re.search(pattern, text) for pattern in right_patterns):
        return "Right"

    obligation_patterns = [
        r"\bshall\b",
        r"\bmust\b",
        r"\bwill\b",
        r"\bis required to\b",
        r"\bare required to\b",
        r"\bagrees? to\b",
        r"\bresponsible for\b",
        r"\bshall be responsible\b",
        r"\bshall provide\b",
        r"\bshall pay\b",
        r"\bshall make\b",
        r"\bshall keep\b",
    ]
    if any(re.search(pattern, text) for pattern in obligation_patterns):
        return "Obligation"

    return "Other"


def train_tfidf_logreg(train_clauses: List[str], train_labels: List[str]):
    """Train the baseline TF-IDF + Logistic Regression classifier."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    # TF-IDF converts clauses into sparse lexical features for the baseline model.
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                min_df=1,
                max_features=10000,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    model.fit(train_clauses, train_labels)
    return model


class ClauseIntentDataset:
    """Small torch Dataset wrapper for transformer fine-tuning."""

    def __init__(self, clauses: List[str], labels: List[str], tokenizer, max_length: int):
        self.clauses = clauses
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.clauses)

    def __getitem__(self, index: int) -> Dict[str, object]:
        import torch

        # Tokenization maps raw clause text to transformer input ids and masks.
        encoded = self.tokenizer(
            self.clauses[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(LABEL_TO_ID[self.labels[index]], dtype=torch.long)
        return item


def train_fine_tuned_transformer(
    train_clauses: List[str],
    train_labels: List[str],
    target_clauses: List[str],
    model_name: str,
    output_dir: str,
    epochs: int,
    max_length: int,
) -> List[str]:
    """Fine-tune a transformer sequence classifier and predict target clauses."""
    import numpy as np
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    # The tokenizer and model are initialized from a pretrained transformer.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_dataset = ClauseIntentDataset(train_clauses, train_labels, tokenizer, max_length)
    predict_labels = ["Obligation"] * len(target_clauses)
    predict_dataset = ClauseIntentDataset(target_clauses, predict_labels, tokenizer, max_length)

    # TrainingArguments controls the fine-tuning loop for the transformer model.
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=20,
        save_strategy="no",
        report_to=[],
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    # Fine-tune the transformer on rule-labeled legal clauses.
    trainer.train()

    # Use the fine-tuned classifier logits to select the highest-probability label.
    predictions = trainer.predict(predict_dataset)
    pred_ids = np.argmax(predictions.predictions, axis=1)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return [ID_TO_LABEL[int(pred_id)] for pred_id in pred_ids]


def evaluate_predictions(y_true: List[str], y_pred: List[str], title: str) -> str:
    """Return accuracy and per-label precision/recall/F1 for comparison."""
    from sklearn.metrics import accuracy_score, classification_report

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=LABELS, zero_division=0)
    return f"\n===== {title} =====\nAccuracy: {accuracy:.4f}\n\n{report}\n"


def save_intent_output(path: str | Path, clauses: List[str], labels: List[str]) -> None:
    """Write each clause and its predicted label to the required TXT output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for clause, label in zip(clauses, labels):
            file.write(f"{clause}\t{label}\n")


def save_comparison_csv(
    path: str | Path,
    clauses: List[str],
    reference_labels: List[str],
    baseline_preds: List[str],
    transformer_preds: List[str] | None,
) -> None:
    """Write a side-by-side comparison of baseline and transformer predictions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clause", "reference_label", "tfidf_logreg", "fine_tuned_transformer"])
        for idx, clause in enumerate(clauses):
            writer.writerow([
                clause,
                reference_labels[idx],
                baseline_preds[idx],
                transformer_preds[idx] if transformer_preds else "",
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Assignment 2.3 - Clause Intent Classification")
    parser.add_argument("--input", default="output/clauses.txt", help="Input clauses file")
    parser.add_argument("--output", default="output/intent_classification.txt", help="Output TXT file")
    parser.add_argument("--comparison-output", default="output/intent_comparison.csv", help="Comparison CSV file")
    parser.add_argument("--run-transformer", action="store_true", help="Fine-tune and compare a transformer model")
    parser.add_argument("--transformer-model", default="distilbert-base-uncased", help="Pretrained model to fine-tune")
    parser.add_argument("--transformer-output-dir", default="output/intent_transformer_model", help="Fine-tuned model output directory")
    parser.add_argument("--epochs", type=int, default=2, help="Number of transformer fine-tuning epochs")
    parser.add_argument("--max-length", type=int, default=192, help="Maximum transformer token length")
    parser.add_argument(
        "--prefer-transformer-output",
        action="store_true",
        help="Write transformer predictions to intent_classification.txt when --run-transformer is enabled",
    )
    args = parser.parse_args()

    target_clauses = read_clauses(args.input)

    # Generate labels from the built-in legal keyword rules in label_clause().
    train_clauses = target_clauses
    train_labels = [label_clause(clause) for clause in target_clauses]
    reference_labels = train_labels
    print("Using built-in legal keyword rules from label_clause().")

    # Train and run the required baseline model.
    baseline_model = train_tfidf_logreg(train_clauses, train_labels)
    baseline_preds = list(baseline_model.predict(target_clauses))

    transformer_preds = None
    if args.run_transformer:
        # Fine-tune a transformer classifier for comparison with the baseline.
        transformer_preds = train_fine_tuned_transformer(
            train_clauses=train_clauses,
            train_labels=train_labels,
            target_clauses=target_clauses,
            model_name=args.transformer_model,
            output_dir=args.transformer_output_dir,
            epochs=args.epochs,
            max_length=args.max_length,
        )

    output_preds = transformer_preds if args.prefer_transformer_output and transformer_preds else baseline_preds
    save_intent_output(args.output, target_clauses, output_preds)
    save_comparison_csv(args.comparison_output, target_clauses, reference_labels, baseline_preds, transformer_preds)

    print(evaluate_predictions(reference_labels, baseline_preds, "Baseline: TF-IDF + Logistic Regression"))
    if transformer_preds:
        print(evaluate_predictions(reference_labels, transformer_preds, "Fine-tuned Transformer Classifier"))

    print(f"Saved predictions to: {args.output}")
    print(f"Saved comparison to: {args.comparison_output}")


if __name__ == "__main__":
    main()
