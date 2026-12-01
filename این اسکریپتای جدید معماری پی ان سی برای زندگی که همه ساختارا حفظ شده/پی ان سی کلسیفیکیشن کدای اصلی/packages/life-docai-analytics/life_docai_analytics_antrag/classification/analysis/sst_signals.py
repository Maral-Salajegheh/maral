"""OCR text signals per stack for the SST rules. First signals: bAV and Unterstützungskasse (AMB / AMU).

Streams the OCR cache of the batch once, marks per page which patterns match, and writes one row per stack with
the number of pages per signal. The report shows the share of stacks per SST that have each signal and, when
datamatrix_decode has run for the batch, how far the signals reach the AMB/AMU stacks without kzbAV.
"""

import argparse
import json
import re

import pandas as pd

from ..training.config import PipelineConfig
from .datamatrix_decode import load_pages

# Patterns run on normalised text (lower case, umlauts folded, whitespace collapsed). The field labels are printed
# on every standard Technikblatt, so a pattern always needs the value, not only the label.
SIGNALS = {
    "routing_bav": r"routing ?: ?bav\b",
    "dfw_direktversicherung": r"durchfu(?:e)?hrungsweg ?: ?direktversicherung",
    "dfw_unterstuetzungskasse": r"durchfu(?:e)?hrungsweg ?: ?unterstu(?:e)?tzungskasse",
    "vn_unterstuetzungskasse": r"unterstu(?:e)?tzungskasse axa e\. ?v",
    "finanzierung_ag": r"finanzierungsart ?: ?ag\b",
    "any_unterstuetzungskasse": r"unterstu(?:e)?tzungskasse",  # broad on purpose: measures false positives
}
BAV_SIGNALS = ["routing_bav", "dfw_direktversicherung", "dfw_unterstuetzungskasse", "vn_unterstuetzungskasse"]
PATTERNS = {name: re.compile(pattern) for name, pattern in SIGNALS.items()}
FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})


def normalise(text):
    return re.sub(r"\s+", " ", text.lower().translate(FOLD))


def page_signals(ocr_path, paths):
    """{image_path: {signal: bool}} for the pages in paths; the OCR cache is streamed, never held as text."""
    flags = {}
    with ocr_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["image_path"] in paths:
                text = normalise(row["text"])
                flags[row["image_path"]] = {name: bool(p.search(text)) for name, p in PATTERNS.items()}
    return flags


def stack_signals(pages, flags):
    """One row per stack: MIDs, SSTs, pages, pages with OCR and the number of pages per signal."""
    page_table = pd.DataFrame.from_dict(flags, orient="index").rename_axis("image_path").reset_index()
    merged = pages.merge(page_table.assign(ocr=True), on="image_path", how="left")
    merged[list(SIGNALS) + ["ocr"]] = merged[list(SIGNALS) + ["ocr"]].fillna(False).astype(bool)
    grouped = merged.groupby("stack_id")
    table = grouped[list(SIGNALS)].sum()
    table.insert(0, "mids", grouped["masterindex_id"].agg(lambda s: " ".join(dict.fromkeys(s))))
    table.insert(1, "sst", grouped["sst"].agg(lambda s: " ".join(sorted(set(s)))))
    table.insert(2, "pages", grouped.size())
    table.insert(3, "ocr_pages", grouped["ocr"].sum())
    return table.reset_index()[["mids", "stack_id", *table.columns[1:]]]


def share_per_sst(table):
    """Percent of stacks per SST with at least one page that has the signal."""
    share = (table[list(SIGNALS)] > 0).groupby(table["sst"]).mean().mul(100).round(1)
    return share.assign(stacks=table.groupby("sst").size())


def bav_coverage(table, status_path):
    """AMB/AMU stacks: kzbAV read from the Data Matrix versus the OCR bAV signals."""
    status = pd.read_csv(status_path, dtype=str, usecols=["stack_id", "kzbAV"])
    rows = table.merge(status, on="stack_id", how="left")
    rows = rows[rows["sst"].isin(["AMB", "AMU"])]
    kzbav = rows["kzbAV"].fillna("").ne("").rename("kzbAV_read")
    return pd.crosstab([rows["sst"], kzbav], (rows[BAV_SIGNALS] > 0).any(axis=1).rename("ocr_bav_signal"))


def report(table, config, output):
    pd.set_option("display.width", 250)
    table.to_csv(output, index=False)
    missing = (table["pages"] - table["ocr_pages"]).sum()
    print(f"stacks: {len(table)}  pages without OCR: {missing}")
    print("\nShare of stacks with the signal, per SST (%)")
    print(share_per_sst(table).to_string())
    status_path = config.results_dir / "datamatrix" / "tb_stack_status.csv"
    if status_path.exists():
        print("\nAMB / AMU: kzbAV from the Data Matrix versus the OCR bAV signals (stacks)")
        print(bav_coverage(table, status_path).to_string())
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--limit-stacks", type=int, help="first N stacks (smoke runs)")
    args = parser.parse_args()

    config = PipelineConfig(batch_id=args.batch_id)
    out_dir = config.results_dir / "sst_signals"
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = load_pages(config, args.limit_stacks)
    flags = page_signals(config.ocr_text_file, set(pages["image_path"]))
    report(stack_signals(pages, flags), config, out_dir / "stack_signals.csv")


if __name__ == "__main__":
    main()
