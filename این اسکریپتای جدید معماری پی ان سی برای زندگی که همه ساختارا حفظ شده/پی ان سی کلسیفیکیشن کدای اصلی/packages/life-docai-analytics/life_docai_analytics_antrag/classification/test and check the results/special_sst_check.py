"""Model predictions on a prediction-only batch: page classes, document boundaries and predicted classes per SST."""

import argparse
import json

import pandas as pd

from ..training.config import CLASS_TO_ID, PipelineConfig
from ..training.data import LABELED_SSTS
from ..training.evaluation import classification_metrics

START_THRESHOLD = 0.5  # same rule as evaluation.predicted_documents
LABEL_COLUMNS = ["page_identity", "sst", "doc_id", "has_label"]


def load_pages(config, predictions_path):
    """One row per page: the prediction plus sst, doc_id and has_label from stack_pages.csv."""
    predictions = pd.read_csv(predictions_path, dtype=str)
    labels = pd.read_csv(config.model_pages_csv, dtype=str, usecols=LABEL_COLUMNS)
    pages = predictions.merge(labels, on="page_identity", how="left", validate="one_to_one")
    if pages["sst"].isna().any():
        raise ValueError("Predictions contain pages that are not in stack_pages.csv")
    pages["stack_position"] = pages["stack_position"].astype(int)
    pages["true_start"] = pages["segmentation_target"].astype(int) == 1
    pages["pred_start"] = pages["document_start_probability"].astype(float) >= START_THRESHOLD
    return pages.sort_values(["stack_id", "stack_position"])


def page_class_metrics(pages):
    """Precision, recall and F1 on the pages that carry a page label (A00, G07, MAD, TB0)."""
    labelled = pages[pages["has_label"] == "True"]
    truth = [CLASS_TO_ID[label] for label in labelled["page_class"]]
    pred = [CLASS_TO_ID[label] for label in labelled["predicted_class"]]
    return classification_metrics(truth, pred)


def inner_pages(pages):
    """Pages after the first page of their stack; the first page is always a document start."""
    inner = pages[pages["stack_position"] > 1]
    return inner.assign(correct=inner["true_start"] & inner["pred_start"],
                        extra=~inner["true_start"] & inner["pred_start"],
                        missed=inner["true_start"] & ~inner["pred_start"])


def boundaries_by_sst(pages):
    """Per SST: correct, extra and missed document starts (SST of the page's own document)."""
    return inner_pages(pages).groupby("sst").agg(
        pages=("stack_id", "size"), correct=("correct", "sum"), extra=("extra", "sum"), missed=("missed", "sum"))


def stack_errors(pages):
    """Stacks ordered by boundary errors, so only the worst ones are checked by eye."""
    errors = inner_pages(pages).groupby("stack_id").agg(
        extra=("extra", "sum"), missed=("missed", "sum"), ssts=("sst", lambda s: " ".join(sorted(set(s)))))
    errors["errors"] = errors["extra"] + errors["missed"]
    errors = errors.join(pages.groupby("stack_id").size().rename("pages"))
    return errors.sort_values("errors", ascending=False)


def stack_type(ssts, docs):
    """one_document, one_sst_several_documents, mixed (special SST + A00/G07/MAD), several_special_ssts."""
    special = [sst for sst in ssts if sst not in LABELED_SSTS]
    if not special:
        return "A00_G07_MAD_only"
    if len(special) < len(ssts):
        return "mixed"
    if len(special) > 1:
        return "several_special_ssts"
    return "one_document" if docs == 1 else "one_sst_several_documents"


def stack_types(pages):
    """One row per stack: number of documents (doc_id), its SSTs and its type."""
    stacks = pages.groupby("stack_id").agg(docs=("doc_id", "nunique"), ssts=("sst", lambda s: sorted(set(s))))
    stacks["type"] = [stack_type(ssts, docs) for ssts, docs in zip(stacks["ssts"], stacks["docs"])]
    stacks["special_sst"] = [" ".join(s for s in ssts if s not in LABELED_SSTS) or "-" for ssts in stacks["ssts"]]
    stacks["ssts"] = stacks["ssts"].str.join(" ")
    return stacks


def stack_types_by_sst(stacks):
    """Stacks per special SST and type, with the share of stacks that are one single document."""
    table = pd.crosstab(stacks["special_sst"], stacks["type"])
    one = table["one_document"] if "one_document" in table else 0
    table["one_document_%"] = (100 * one / table.sum(axis=1)).round(1)
    return table


def print_page_class(metrics):
    print("\n1. Page classes (pages with a label)")
    print(pd.DataFrame(metrics["per_class"]).T.round(3).to_string())
    print(f"macro_f1: {metrics['macro_f1']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--predictions", required=True, help="CSV written by predict_stage2")
    args = parser.parse_args()

    pd.set_option("display.width", 250)
    config = PipelineConfig(batch_id=args.batch_id)
    out_dir = config.results_dir / "special_sst_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = load_pages(config, args.predictions)

    metrics = page_class_metrics(pages)
    print_page_class(metrics)
    (out_dir / "page_class_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    boundaries = boundaries_by_sst(pages)
    print("\n2. Document starts per SST (stack position 1 left out)")
    print(boundaries.to_string())
    boundaries.to_csv(out_dir / "boundaries_by_sst.csv")

    classes = pd.crosstab(pages["sst"], pages["predicted_class"])
    print("\n3. Predicted page class per SST")
    print(classes.to_string())
    classes.to_csv(out_dir / "predicted_class_by_sst.csv")

    errors = stack_errors(pages)
    errors.to_csv(out_dir / "stack_boundary_errors.csv")
    print(f"\nStacks with boundary errors: {(errors['errors'] > 0).sum()} of {len(errors)}")

    stacks = stack_types(pages)
    by_sst = stack_types_by_sst(stacks)
    print("\n4. Stack types per special SST (one_document_% = share of stacks that are one document)")
    print(by_sst.to_string())
    print(stacks["type"].value_counts().to_string())
    stacks.to_csv(out_dir / "stack_types.csv")
    by_sst.to_csv(out_dir / "stack_types_by_sst.csv")
    print(out_dir)


if __name__ == "__main__":
    main()
