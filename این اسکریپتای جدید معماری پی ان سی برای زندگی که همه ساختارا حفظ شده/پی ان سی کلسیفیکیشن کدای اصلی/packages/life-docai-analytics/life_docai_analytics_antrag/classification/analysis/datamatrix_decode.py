"""Data Matrix decode per stack: Technikblatt status, form numbers and contract fields from the AXA03 payloads.

Step 1 reads every page of stack_pages.csv once with zxing and caches the raw texts (datamatrix_texts.jsonl).
Step 2 runs the fallback only on the Data Matrix pages of stacks with incomplete containers (datamatrix_fallback.jsonl).
Step 3 joins the texts of each stack and writes one row per stack. --save-payloads also writes the decoded XML
per stack for field extraction (personal data: keep them in the batch folder).
"""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd
from tqdm import tqdm

from ..training.config import PipelineConfig
from .tb_datamatrix_check import (HEADER, REQUIRED, complete_containers, fallback_texts, load_gray, payload, read_chunks,
                                  zxing_texts)

TB_FORMS = {"D21011325", "D21011326", "D21012001"}
FORM_PATTERN = re.compile(r"^AXA01(D\d{8})")
EMAIL_HEADER = re.compile(r"Absender:[\s\S]*Empf(?:ae|ä)nger:")  # first page of an email; not an E00 signal by itself
# Contract fields read from the decoded XML: tag name -> container (0000000103 Angebot, 0000000102 Antrag).
FIELDS = {"kzbAV": "0000000103", "c_schicht": "0000000103", "kzFinanz": "0000000103", "mandantId": "0000000103",
          "c_gesellschaft": "0000000103", "pdId": "0000000103", "companyId": "0000000102"}
READERS = {"zxing": zxing_texts, "fallback": fallback_texts}


# ---------------------------------------------------------------------------
# Page caches (raw Data Matrix texts per image_path)
# ---------------------------------------------------------------------------

def read_cache(path):
    """{image_path: [texts]}; a line cut off by an interruption is skipped, so its page is read again."""
    cache = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cache[row["image_path"]] = row["texts"]
    return cache


def read_page(task):
    """Texts of one page; an unreadable image gives no texts and its error message."""
    image_path, full_path, reader = task
    try:
        return image_path, READERS[reader](load_gray(full_path)), None
    except Exception as error:
        return image_path, [], f"{error.__class__.__name__}: {error}"


def cache_pages(paths, config, reader, cache_path, workers):
    """Run the reader on every page that is not cached yet; append one JSON line per page."""
    cache = read_cache(cache_path)
    pending = [path for path in dict.fromkeys(paths) if path not in cache]
    print(f"{reader}: cached={len(cache)} pending={len(pending)}")
    if not pending:
        return cache
    tasks = [(path, str(config.render_root / path), reader) for path in pending]
    errors = 0
    with cache_path.open("a", encoding="utf-8") as handle, \
            ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for path, texts, error in tqdm(pool.map(read_page, tasks, chunksize=16), total=len(tasks), desc=reader):
            handle.write(json.dumps({"image_path": path, "texts": texts, "error": error}, ensure_ascii=False) + "\n")
            handle.flush()
            cache[path] = texts
            errors += error is not None
    print(f"{reader}: unreadable images={errors}")
    return cache


# ---------------------------------------------------------------------------
# Stack decode
# ---------------------------------------------------------------------------

def form_numbers(page_texts):
    """AXA form numbers of the stack, from the AXA01 codes (on every AXA form, not only the Technikblatt)."""
    return sorted({match.group(1) for texts in page_texts for text in texts if (match := FORM_PATTERN.match(text))})


def decode_texts(page_texts):
    """AXA03 chunks, chunk totals, complete containers, conflicting containers and payloads.

    A container with conflicting chunks (two Technikblätter mixed) gets no payload: its fields would be wrong.
    """
    chunks, totals, _, conflicts = read_chunks(page_texts)
    complete = complete_containers(chunks, totals)
    return chunks, totals, complete, conflicts, {c: payload(chunks, c) for c in complete - conflicts}


def needs_fallback(page_texts):
    """A Technikblatt is there (AXA03 chunks or a TB form) but its containers are incomplete."""
    chunks, totals, complete, _, _ = decode_texts(page_texts)
    has_tb = bool(chunks) or bool(set(form_numbers(page_texts)) & TB_FORMS)
    return has_tb and (not REQUIRED <= complete or complete != set(chunks))


def fallback_pages(pages, cache):
    """Pages with at least one Data Matrix in the stacks that need the fallback."""
    paths = []
    for _, stack in pages.groupby("stack_id", sort=False):
        texts = [cache[path] for path in stack["image_path"]]
        if needs_fallback(texts):
            paths += [path for path, page_texts in zip(stack["image_path"], texts) if page_texts]
    return paths


def tb_status(chunks, complete, conflicts, undecodable, forms):
    """no_tb, broken, intact; unknown when two Technikblätter are mixed or a payload does not open."""
    if conflicts or undecodable:
        return "unknown"
    if not chunks and not set(forms) & TB_FORMS:
        return "no_tb"
    return "intact" if REQUIRED <= complete else "broken"


def status_of(page_texts):
    """Technikblatt status of a list of page texts."""
    chunks, _, complete, conflicts, payloads = decode_texts(page_texts)
    undecodable = sorted(c for c, data in payloads.items() if data is None)
    return tb_status(chunks, complete, conflicts, undecodable, form_numbers(page_texts))


def contract_fields(payloads):
    """Values of FIELDS in the decoded XML; several values (several Technikblätter) are joined with |."""
    row = {}
    for name, container in FIELDS.items():
        text = (payloads.get(container) or b"").decode("utf-8", errors="replace")
        row[name] = "|".join(dict.fromkeys(re.findall(rf"<(?:\w+:)?{name}>([^<]*)</", text)))
    return row


def container_columns(chunks, totals, complete, conflicts, undecodable):
    return {"containers": " ".join(sorted(chunks)), "complete": " ".join(sorted(complete)),
            "missing_chunks": " ".join(f"{c}:{totals[c] - len(chunks[c])}" for c in sorted(chunks) if c not in complete),
            "conflicting_chunks": " ".join(sorted(conflicts)), "undecodable": " ".join(undecodable)}


def tb_page_locations(stack, merged):
    """MID:pdf page of every page with an AXA03 chunk, to open the Technikblatt in the original PDF."""
    return " ".join(f"{mid}:{page}" for mid, page, texts in zip(stack["masterindex_id"], stack["pdf_page_number"], merged)
                    if any(text.startswith(HEADER) for text in texts))


def stack_row(stack, cache, fallback, emails):
    """One row per stack, and the payloads of its complete containers."""
    paths = list(stack["image_path"])
    primary = [cache[path] for path in paths]
    merged = [list(dict.fromkeys(cache[path] + fallback.get(path, []))) for path in paths]
    chunks, totals, complete, conflicts, payloads = decode_texts(merged)
    undecodable = sorted(c for c, data in payloads.items() if data is None)
    forms = form_numbers(merged)
    row = {"sst": " ".join(sorted(set(stack["sst"]))), "pages": len(paths),
           "datamatrix_pages": sum(bool(texts) for texts in merged), "email_pages": sum(p in emails for p in paths),
           "tb_pages": tb_page_locations(stack, merged), "forms": " ".join(forms),
           "fallback_used": any(path in fallback for path in paths),
           "tb_status_before_fallback": status_of(primary),
           "tb_status": tb_status(chunks, complete, conflicts, undecodable, forms)}
    return {**row, **container_columns(chunks, totals, complete, conflicts, undecodable), **contract_fields(payloads)}, payloads


def save_payloads(stack_id, payloads, directory):
    for container, data in payloads.items():
        if data is not None:
            (directory / f"{stack_id}_{container}.xml").write_bytes(data)


def stack_rows(pages, cache, fallback, emails, payload_dir):
    rows = []
    for stack_id, stack in pages.groupby("stack_id", sort=False):
        row, payloads = stack_row(stack, cache, fallback, emails)
        rows.append({"mids": " ".join(dict.fromkeys(stack["masterindex_id"])), "stack_id": stack_id, **row})
        if payload_dir:
            save_payloads(stack_id, payloads, payload_dir)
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