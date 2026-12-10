"""Email pages of a batch: the email or letter that comes with the documents, with up to 2 continuation pages.

Kinds of a page (on normalised OCR text):
- email: print header of the AXA mailbox ("Absender: ... Empfänger:", "Empfangen am:") or at least 3 of the 4 email
  field labels (Von:, Gesendet:, An:, Betreff:)
- letter: a salutation ("Sehr geehrte") and a closing ("Mit freundlichen Grüßen", ...) on the page
- continuation: the next PDF page of the same MID after an email / letter / continuation page whose message is not
  closed yet (no closing in its last third), at most MAX_CONTINUATION pages in a row, and itself no email / letter
A page with an AXA form or Technikblatt code (AXA01 / AXA03, from the datamatrix_signals cache) is never an email
page. sst_signals.py uses the same kinds; this script writes them per page to check them.
"""

import argparse
import json
import re

import pandas as pd

from ..training.config import PipelineConfig
from .datamatrix import FORM_PATTERN, HEADER, read_cache
from .datamatrix_signals import load_pages

MAILBOX = re.compile(r"absender ?:.*empfa(?:e)?nger ?:|empfangen am ?:")
EMAIL_FIELDS = [re.compile(p) for p in (r"\b(?:von|from) ?:", r"\b(?:gesendet|sent) ?:", r"\b(?:an|to) ?:",
                                        r"\b(?:betreff|subject) ?:")]
MIN_FIELDS = 3
# Closing of a message ("Mit freundlichen Grüßen", "Freundliche Grüße", "Liebe Grüße", "Beste Grüße", "Gruß",
# "Vielen Dank", "MfG", "VG", "LG"); umlauts folded, ß -> ss.
CLOSING = re.compile(r"gruss(?:e|en)?\b|grusst\b|vielen dank|herzlichen dank|\b(?:mfg|vg|lg)\b")
LETTER = re.compile(r"sehr geehrte")
END_SHARE = 1 / 3  # a closing counts only in the last third of the page text
MAX_CONTINUATION = 2
FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})


def normalise(text):
    return re.sub(r"\s+", " ", text.lower().translate(FOLD))


def ocr_rows(ocr_path, paths):
    """(image_path, raw text) of the pages in paths, streamed from the OCR cache."""
    with ocr_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["image_path"] in paths:
                yield row["image_path"], row["text"]


def code_pages(datamatrix_cache):
    """image_path of the pages with an AXA form or Technikblatt code; empty when datamatrix_signals has not run."""
    if not datamatrix_cache.exists():
        print(f"No Data Matrix cache at {datamatrix_cache}: AXA forms are not excluded from the email pages")
    cache = read_cache(datamatrix_cache)
    return {path for path, texts in cache.items()
            if any(FORM_PATTERN.match(text) or text.startswith(HEADER) for text in texts)}


def is_closed(text):
    """A closing in the last third of the page: the message ends on this page."""
    return bool(CLOSING.search(text[int(len(text) * (1 - END_SHARE)):]))


def own_kind(text, has_code):
    """email, letter or "" from the page alone (continuation needs the page before)."""
    if has_code:
        return ""
    if MAILBOX.search(text) or sum(bool(field.search(text)) for field in EMAIL_FIELDS) >= MIN_FIELDS:
        return "email"
    if LETTER.search(text) and CLOSING.search(text):
        return "letter"
    return ""


def page_features(text, has_code):
    """What the kinds of a stack need from one normalised page."""
    return {"own_kind": own_kind(text, has_code), "closed": is_closed(text), "code": has_code}


def stack_kinds(locations, features):
    """Kind per page of one stack; locations (MID, pdf page number) and features in PDF order."""
    kinds, open_message, run, previous = [], False, 0, None
    for (mid, page), feature in zip(locations, features):
        follows = previous == (mid, page - 1)
        if feature["own_kind"]:
            kind, run = feature["own_kind"], 0
        elif open_message and follows and run < MAX_CONTINUATION and not feature["code"]:
            kind, run = "continuation", run + 1
        else:
            kind = ""
        open_message = bool(kind) and not feature["closed"]
        kinds.append(kind)
        previous = (mid, page)
    return kinds


def in_pdf_order(pages):
    pdf_page = pages["pdf_page_number"].astype(int)
    return pages.assign(_pdf_page=pdf_page).sort_values(["stack_id", "masterindex_id", "_pdf_page"])


def email_kinds(pages, features):
    """{image_path: kind} for all pages; pages without OCR have no features and are never email pages."""
    empty = {"own_kind": "", "closed": True, "code": False}
    kinds = {}
    for _, stack in in_pdf_order(pages).groupby("stack_id", sort=False):
        locations = list(zip(stack["masterindex_id"], stack["_pdf_page"]))
        stack_features = [features.get(path, empty) for path in stack["image_path"]]
        kinds.update(zip(stack["image_path"], stack_kinds(locations, stack_features)))
    return kinds


def read_features(ocr_path, paths, codes):
    return {path: page_features(normalise(text), path in codes) for path, text in ocr_rows(ocr_path, paths)}


def email_page_rows(pages, kinds, features):
    """One row per email page, in PDF order."""
    rows = in_pdf_order(pages)
    rows = rows[rows["image_path"].map(kinds).fillna("").ne("")]
    table = rows[["stack_id", "sst", "stack_position", "image_path"]].copy()
    table.insert(2, "page", rows["masterindex_id"] + ":" + rows["pdf_page_number"])
    table.insert(3, "kind", rows["image_path"].map(kinds))
    table.insert(4, "closed", rows["image_path"].map(lambda path: features[path]["closed"]))
    return table


def report(pages, rows, output):
    pd.set_option("display.width", 250)
    rows.to_csv(output, index=False)
    stacks = pages.groupby("stack_id")["sst"].agg(lambda s: " ".join(sorted(set(s))))
    per_stack = rows.groupby("stack_id").size().reindex(stacks.index, fill_value=0)
    summary = pd.DataFrame({"stacks": stacks.groupby(stacks).size(),
                            "with_email_%": per_stack.gt(0).groupby(stacks).mean().mul(100).round(1),
                            "email_pages_mean": per_stack.groupby(stacks).mean().round(2)})
    print(f"email pages: {len(rows)}  stacks with an email page: {rows['stack_id'].nunique()} of {len(stacks)}")
    print(f"per kind: {rows['kind'].value_counts().to_dict()}")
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
    codes = code_pages(config.classification_output / "datamatrix_texts.jsonl")
    features = read_features(config.ocr_text_file, set(pages["image_path"]), codes)
    rows = email_page_rows(pages, email_kinds(pages, features), features)
    report(pages, rows, out_dir / "email_pages.csv")


if __name__ == "__main__":
    main()
