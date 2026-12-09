"""Email pages of a batch: reads the OCR text of every page and writes one row per email page.

An email page has the print header of the AXA mailbox ("Absender: ... Empfänger:" or "Empfangen am:") or at least
3 of the 4 email field labels (Von:, Gesendet:, An:, Betreff:). has_form marks pages with an AXA01 form code (from
the datamatrix_signals cache), for checking only: they are not removed.
"""

import argparse
import re

import pandas as pd

from ..training.config import PipelineConfig
from .datamatrix import FORM_PATTERN, read_cache
from .datamatrix_signals import load_pages
from .sst_signals import normalise, ocr_rows

MAILBOX = re.compile(r"absender ?:.*empfa(?:e)?nger ?:|empfangen am ?:")
EMAIL_FIELDS = [re.compile(p) for p in (r"\b(?:von|from) ?:", r"\b(?:gesendet|sent) ?:", r"\b(?:an|to) ?:",
                                        r"\b(?:betreff|subject) ?:")]
MIN_FIELDS = 3


def page_markers(text):
    """Mailbox header and number of email field labels on one normalised page."""
    return {"mailbox_header": bool(MAILBOX.search(text)),
            "email_fields": sum(bool(field.search(text)) for field in EMAIL_FIELDS)}


def is_email(markers):
    return markers["mailbox_header"] or markers["email_fields"] >= MIN_FIELDS


def form_pages(datamatrix_cache):
    cache = read_cache(datamatrix_cache)
    return {path for path, texts in cache.items() if any(FORM_PATTERN.match(text) for text in texts)}


def email_page_rows(pages, ocr_path, forms):
    """One row per email page, in the order of the stack."""
    markers = {path: page_markers(normalise(text)) for path, text in ocr_rows(ocr_path, set(pages["image_path"]))}
    found = pages[pages["image_path"].map(lambda path: path in markers and is_email(markers[path]))]
    rows = found[["stack_id", "sst", "stack_position", "image_path"]].copy()
    rows.insert(2, "page", found["masterindex_id"] + ":" + found["pdf_page_number"])
    rows["mailbox_header"] = found["image_path"].map(lambda path: markers[path]["mailbox_header"])
    rows["email_fields"] = found["image_path"].map(lambda path: markers[path]["email_fields"])
    rows["has_form"] = found["image_path"].isin(forms)
    return rows


def report(pages, rows, output):
    pd.set_option("display.width", 250)
    rows.to_csv(output, index=False)
    stacks = pages.groupby("stack_id")["sst"].agg(lambda s: " ".join(sorted(set(s))))
    per_stack = rows.groupby("stack_id").size().reindex(stacks.index, fill_value=0)
    summary = pd.DataFrame({"stacks": stacks.groupby(stacks).size(),
                            "with_email_%": per_stack.gt(0).groupby(stacks).mean().mul(100).round(1),
                            "email_pages_mean": per_stack.groupby(stacks).mean().round(2)})
    print(f"email pages: {len(rows)}  stacks with an email page: {rows['stack_id'].nunique()} of {len(stacks)}")
    print(f"found by: mailbox header {rows['mailbox_header'].sum()}, "
          f"email fields only {(~rows['mailbox_header']).sum()}, with an AXA01 form code {rows['has_form'].sum()}")
    print("\nPer SST")
    print(summary.to_string())
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--limit-stacks", type=int, help="first N stacks (smoke runs)")
    args = parser.parse_args()

    config = PipelineConfig(batch_id=args.batch_id)
    out_dir = config.results_dir / "email_pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = load_pages(config, args.limit_stacks)
    forms = form_pages(config.classification_output / "datamatrix_texts.jsonl")
    rows = email_page_rows(pages, config.ocr_text_file, forms)
    report(pages, rows, out_dir / "email_pages.csv")


if __name__ == "__main__":
    main()
