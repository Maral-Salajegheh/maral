"""Data Matrix signals per stack: Technikblatt status, form numbers and contract fields from the AXA03 payloads.

Step 1 reads every page of stack_pages.csv once with zxing and caches the raw texts (datamatrix_texts.jsonl).
Step 2 runs the fallback only on the Data Matrix pages of stacks with incomplete containers (datamatrix_fallback.jsonl).
Step 3 joins the texts of each stack and writes one row per stack. A stack can hold several Technikblätter (split by
consecutive PDF pages): the stack is broken if one of them is broken, intact if all are intact; the contract fields
come from the intact ones. --save-payloads also writes the decoded XML
per stack for field extraction (personal data: keep them in the batch folder).
"""

import argparse
import json
import re

import pandas as pd

from ..training.config import PipelineConfig
from .datamatrix import (HEADER, REQUIRED, TB_FORMS, cache_pages, contract_fields, decode_texts, form_numbers,
                         technikblaetter, technikblatt_groups)

EMAIL_HEADER = re.compile(r"Absender:[\s\S]*Empf(?:ae|ä)nger:")  # first page of an email; not an E00 signal by itself


# ---------------------------------------------------------------------------
# Stack signals
# ---------------------------------------------------------------------------

def page_locations(stack):
    """(MID, pdf page number) per page: splits the Technikblätter of a stack."""
    return list(zip(stack["masterindex_id"], stack["pdf_page_number"].astype(int)))


def incomplete(page_texts):
    chunks, _, complete, _, _ = decode_texts(page_texts)
    return not REQUIRED <= complete or complete != set(chunks)


def needs_fallback(locations, page_texts):
    """A Technikblatt form without AXA03 chunks, or a Technikblatt with incomplete containers."""
    groups = technikblatt_groups(locations, page_texts)
    if not groups:
        return bool(set(form_numbers(page_texts)) & TB_FORMS)
    return any(incomplete(texts) for texts in groups)


def fallback_pages(pages, cache):
    """Pages with at least one Data Matrix in the stacks that need the fallback."""
    paths = []
    for _, stack in pages.groupby("stack_id", sort=False):
        texts = [cache[path] for path in stack["image_path"]]
        if needs_fallback(page_locations(stack), texts):
            paths += [path for path, page_texts in zip(stack["image_path"], texts) if page_texts]
    return paths


def container_columns(chunks, totals, complete, conflicts, undecodable):
    return {"containers": " ".join(sorted(chunks)), "complete": " ".join(sorted(complete)),
            "missing_chunks": " ".join(f"{c}:{totals[c] - len(chunks[c])}" for c in sorted(chunks) if c not in complete),
            "conflicting_chunks": " ".join(sorted(conflicts)), "undecodable": " ".join(undecodable)}


def tb_page_locations(stack, merged):
    """MID:pdf page of every page with an AXA03 chunk, to open the Technikblatt in the original PDF."""
    return " ".join(f"{mid}:{page}" for mid, page, texts in zip(stack["masterindex_id"], stack["pdf_page_number"], merged)
                    if any(text.startswith(HEADER) for text in texts))


def stack_row(stack, cache, fallback, emails):
    """One row per stack, and the payloads of its intact Technikblätter.

    The status is checked per Technikblatt; the container columns describe all AXA03 chunks of the stack together.
    """
    paths, locations = list(stack["image_path"]), page_locations(stack)
    primary = [cache[path] for path in paths]
    merged = [list(dict.fromkeys(cache[path] + fallback.get(path, []))) for path in paths]
    status, tb_count, intact = technikblaetter(locations, merged)
    chunks, totals, complete, conflicts, payloads = decode_texts(merged)
    undecodable = sorted(c for c, data in payloads.items() if data is None)
    row = {"sst": " ".join(sorted(set(stack["sst"]))), "pages": len(paths),
           "datamatrix_pages": sum(bool(texts) for texts in merged), "email_pages": sum(p in emails for p in paths),
           "tb_pages": tb_page_locations(stack, merged), "tb_count": tb_count, "forms": " ".join(form_numbers(merged)),
           "fallback_used": any(path in fallback for path in paths),
           "tb_status_before_fallback": technikblaetter(locations, primary)[0], "tb_status": status}
    return {**row, **container_columns(chunks, totals, complete, conflicts, undecodable), **contract_fields(intact)}, intact


def save_payloads(stack_id, intact, directory):
    """One XML per intact Technikblatt and container: <stack_id>_tb<n>_<container>.xml."""
    for number, payloads in enumerate(intact, start=1):
        for container, data in payloads.items():
            (directory / f"{stack_id}_tb{number}_{container}.xml").write_bytes(data)


def stack_rows(pages, cache, fallback, emails, payload_dir):
    rows = []
    for stack_id, stack in pages.groupby("stack_id", sort=False):
        row, intact = stack_row(stack, cache, fallback, emails)
        rows.append({"mids": " ".join(dict.fromkeys(stack["masterindex_id"])), "stack_id": stack_id, **row})
        if payload_dir:
            save_payloads(stack_id, intact, payload_dir)
    return rows


def email_pages(ocr_path):
    """image_path of the pages whose OCR text starts an email (Absender: ... Empfaenger:)."""
    found = set()
    if not ocr_path.exists():
        print(f"No OCR cache at {ocr_path}: email_pages stays 0")
        return found
    with ocr_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if EMAIL_HEADER.search(row["text"]):
                found.add(row["image_path"])
    return found


# ---------------------------------------------------------------------------
# Report and entry point
# ---------------------------------------------------------------------------

def report(result, output):
    pd.set_option("display.width", 250)
    result.to_csv(output, index=False)
    print("\nTechnikblatt status per SST")
    print(pd.crosstab(result["sst"], result["tb_status"], margins=True).to_string())
    print("\nNumber of Technikblätter per SST")
    print(pd.crosstab(result["sst"], result["tb_count"]).to_string())
    print("\nkzbAV per SST")
    print(pd.crosstab(result["sst"], result["kzbAV"].replace("", "-")).to_string())
    rescued = result["tb_status_before_fallback"].eq("broken") & result["tb_status"].eq("intact")
    print(f"\nfallback used: {result['fallback_used'].sum()}  rescued by the fallback: {rescued.sum()}")
    print_fallback_effect(result)
    print_email_split(result)
    print(output)


def print_fallback_effect(result):
    """Status before -> after the fallback: shows which 'intact' stacks only our fallback could read."""
    print("\nTechnikblatt status before -> after the fallback, per SST")
    print(pd.crosstab(result["sst"], result["tb_status_before_fallback"] + " -> " + result["tb_status"]).to_string())


def print_email_split(result):
    """Status per SST for stacks with and without an email page (e.g. a Technikblatt sent later by email)."""
    print("\nTechnikblatt status per SST and email page (True = the stack has an email page)")
    print(pd.crosstab([result["sst"], result["email_pages"] > 0], result["tb_status"]).to_string())


def with_sst(pages):
    """Batches prepared before the sst column (A00/G07/MAD only): the SST is the page class, TB0 belongs to A00."""
    if "sst" not in pages:
        pages["sst"] = pages["page_class"].replace("TB0", "A00")
    return pages


def load_pages(config, limit_stacks):
    columns = {"masterindex_id", "stack_id", "stack_position", "pdf_page_number", "image_path", "sst", "page_class"}
    pages = with_sst(pd.read_csv(config.model_pages_csv, dtype=str, usecols=lambda column: column in columns))
    pages = pages.assign(stack_position=pages["stack_position"].astype(int)).sort_values(["stack_id", "stack_position"])
    if limit_stacks:
        pages = pages[pages["stack_id"].isin(pages["stack_id"].unique()[:limit_stacks])]
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit-stacks", type=int, help="first N stacks (smoke runs)")
    parser.add_argument("--save-payloads", action="store_true", help="write the decoded XML per stack")
    args = parser.parse_args()

    config = PipelineConfig(batch_id=args.batch_id)
    out_dir = config.results_dir / "datamatrix"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload_dir = config.classification_output / "tb_payloads" if args.save_payloads else None
    if payload_dir:
        payload_dir.mkdir(parents=True, exist_ok=True)

    pages = load_pages(config, args.limit_stacks)
    cache = cache_pages(pages["image_path"], config, "zxing", config.classification_output / "datamatrix_texts.jsonl", args.workers)
    fallback = cache_pages(fallback_pages(pages, cache), config, "fallback",
                           config.classification_output / "datamatrix_fallback.jsonl", args.workers)
    emails = email_pages(config.ocr_text_file)
    report(pd.DataFrame(stack_rows(pages, cache, fallback, emails, payload_dir)), out_dir / "tb_stack_status.csv")


if __name__ == "__main__":
    main()
