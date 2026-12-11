"""Conservative email/letter selection per page; sst_signals.py uses the same selection (email_kinds).

email_pages.csv contains selected pages only. email_page_audit.csv contains all
pages, including unselected continuation candidates. No OCR or barcode decoding
is performed here. Group IDs are inferred correspondence IDs, not source doc IDs.
"""
import argparse
import json
import re
import pandas as pd

MAILBOX = re.compile(r"absender\s*:\s*.*empfa(?:e)?nger\s*:|empfangen am\s*:")
EMAIL_FIELDS = [re.compile(p) for p in (r"\b(?:von|from)\s*:", r"\b(?:gesendet|sent)\s*:",
    r"\b(?:an|to)\s*:", r"\b(?:betreff|subject)\s*:")]
MIN_FIELDS = 3
MAX_CONTINUATION = 2
FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})
LETTER = re.compile(r"\bsehr geehrte")
# Applied to individual OCR lines. A greeting at the start of a line counts, also with the name after it on the same
# line ("Mit freundlichen Grüßen Max Muster"); thanks count only as a line of their own, not inside prose.
CLOSING = re.compile(r"^(?:(?:mit\s+)?freundlich(?:e|en)?\s+gruss(?:e|en)?|"
    r"(?:liebe|beste|herzliche|viele)\s+grusse|gruss|freundlich grusst|mfg|vg|lg)\b|"
    r"^(?:vielen|herzlichen) dank[!.,\s]*$")
PAGINATION = re.compile(r"\b(?:seite|page)\s*(\d+)\s*(?:von|of|/)\s*(\d+)\b")
# Only an anchored title near the top, not an occurrence in email prose; checkbox marks before it are skipped.
FORM_TITLE = re.compile(r"^[^a-z0-9]*(?:antrag auf abschluss eines versicherungsvertrag(?:es|s)|"
    r"technikblatt\b|gesundheitserklarung\b|gesundheitsfragen\b|"
    r"sepa[ -]lastschriftmandat\b|direktversicherung mit anwendung des)")
SUBJECT = re.compile(r"^(?:betreff|subject)\s*:\s*(.+)$")


def normalise(text):
    return re.sub(r"\s+", " ", text.lower().translate(FOLD)).strip()


def ocr_rows(ocr_path, paths):
    with ocr_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("image_path") in paths:
                yield row["image_path"], row.get("text") or ""


def code_pages(datamatrix_cache, fallback_cache=None):
    from .datamatrix import FORM_PATTERN, HEADER, read_cache
    found = set()
    for path in (datamatrix_cache, fallback_cache):
        if path is None:
            continue
        if not path.exists():
            print(f"Data Matrix cache missing: {path}; code exclusion is incomplete")
            continue
        for image_path, texts in read_cache(path).items():
            if any(FORM_PATTERN.match(t) or t.startswith(HEADER) for t in texts):
                found.add(image_path)
    return found


def page_features(text, has_code):
    lines = [normalise(line) for line in text.splitlines() if normalise(line)]
    flat = normalise(text)
    header = MAILBOX.search(flat) is not None
    count = sum(bool(p.search(flat)) for p in EMAIL_FIELDS)
    closing = next((line for line in lines if CLOSING.match(line)), "")
    title = next((line for line in lines[:8] if FORM_TITLE.match(line)), "")
    # Flat OCR fallback still requires a title at the beginning of the text.
    if not title and FORM_TITLE.match(flat):
        title = FORM_TITLE.match(flat).group()
    own = ""
    reason = "no_email_evidence"
    if has_code:
        reason = "axa_code"
    elif not flat:
        reason = "missing_or_empty_ocr"
    elif header or count >= MIN_FIELDS:
        # email evidence first: a body line such as "Technikblatt anbei" must not hide the email
        own, reason = "email", "mailbox_header" if header else "email_fields"
    elif title:
        reason = "form_title"
    elif LETTER.search(flat):
        # An unclosed letter start is accepted only with a subject line as extra evidence.
        if closing or any(SUBJECT.match(line) for line in lines[:12]):
            own, reason = "letter", "salutation_and_closing" if closing else "salutation_and_subject"
    nums = set((int(a), int(b)) for a, b in PAGINATION.findall(flat) if 0 < int(a) <= int(b))
    pagination = next(iter(nums)) if len(nums) == 1 else None
    subject = next((SUBJECT.match(line).group(1) for line in lines[:12] if SUBJECT.match(line)), "")
    return dict(own_kind=own, reason=reason, closed=bool(closing), closing_reason=closing,
        code=has_code, has_ocr=bool(flat), form_title=title, mailbox_header=header,
        email_fields=count, pagination=pagination, subject=subject)


def read_features(ocr_path, paths, codes):
    return {path: page_features(text, path in codes) for path, text in ocr_rows(ocr_path, paths)}


def in_pdf_order(pages):
    return pages.assign(_pdf_page=pages["pdf_page_number"].astype(int)).sort_values(
        ["stack_id", "masterindex_id", "_pdf_page"], kind="stable")


def classify_pages(pages, features, codes=(), max_continuation=MAX_CONTINUATION):
    if max_continuation < 0:
        raise ValueError("max_continuation must be >= 0")
    records = []
    for (stack_id, mid), group in in_pdf_order(pages).groupby(["stack_id", "masterindex_id"], sort=False):
        previous = None
        previous_feature = None
        active = False
        run = 0
        number = 0
        group_id = ""
        for row in group.to_dict("records"):
            path, page = row["image_path"], row["_pdf_page"]
            f = features.get(path, page_features("", path in codes))
            follows = previous is not None and page == previous + 1
            kind, reason, selected, assigned_group = "", f["reason"], False, ""
            if not f["has_ocr"] or f["code"] or (f["form_title"] and not f["own_kind"]):
                active = False
            elif f["own_kind"]:
                number += 1
                group_id = f"{stack_id}:{mid}:mail{number}"
                kind, selected, assigned_group = f["own_kind"], True, group_id
                run = 0
            elif active and follows and run < max_continuation:
                prev_num, curr_num = previous_feature["pagination"], f["pagination"]
                same_subject = bool(f["subject"]) and f["subject"] == previous_feature["subject"]
                matching_pages = bool(prev_num and curr_num and curr_num == (prev_num[0] + 1, prev_num[1]))
                # one piece of evidence is enough: consistent page numbers ("Seite 2 von 3" after "Seite 1 von 3") or a
                # repeated subject line; the email print does not repeat "Betreff:" on page 2
                if matching_pages or same_subject:
                    evidence = "matching_pagination" if matching_pages else "matching_subject"
                    kind, reason, selected, assigned_group = "continuation", evidence, True, group_id
                    run += 1
                else:
                    kind, reason = "continuation_candidate", "insufficient_continuation_evidence"
            elif active and follows:
                reason = "continuation_limit"
            active = selected and not f["closed"]
            records.append({**{k: row[k] for k in ("stack_id", "sst", "masterindex_id", "pdf_page_number", "stack_position", "image_path")},
                "page": f"{mid}:{page}", "kind": kind, "selected": selected,
                "email_group_id": assigned_group, "reason": reason,
                **{k: f[k] for k in ("closed", "closing_reason", "has_ocr", "code", "form_title", "mailbox_header", "email_fields")}})
            previous, previous_feature = page, f
    columns = ["stack_id", "sst", "masterindex_id", "pdf_page_number", "stack_position", "image_path", "page", "kind", "selected", "email_group_id", "reason", "closed", "closing_reason", "has_ocr", "code", "form_title", "mailbox_header", "email_fields"]
    return pd.DataFrame(records, columns=columns)


def email_kinds(pages, features, codes=(), max_continuation=MAX_CONTINUATION):
    audit = classify_pages(pages, features, codes, max_continuation)
    return dict(zip(audit["image_path"], audit["kind"].where(audit["selected"], "")))


def main():
    from ..training.config import PipelineConfig
    from .datamatrix_signals import load_pages
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--limit-stacks", type=int)
    parser.add_argument("--max-continuation", type=int, default=MAX_CONTINUATION)
    args = parser.parse_args()
    config = PipelineConfig(batch_id=args.batch_id)
    pages = load_pages(config, args.limit_stacks)
    codes = code_pages(config.classification_output / "datamatrix_texts.jsonl",
                       config.classification_output / "datamatrix_fallback.jsonl")
    features = read_features(config.ocr_text_file, set(pages["image_path"]), codes)
    audit = classify_pages(pages, features, codes, args.max_continuation)
    out = config.results_dir / "email_pages"
    out.mkdir(parents=True, exist_ok=True)
    selected = audit[audit["selected"].eq(True)]
    selected.to_csv(out / "email_pages.csv", index=False)
    audit.to_csv(out / "email_page_audit.csv", index=False)
    print(f"Selected pages: {len(selected)}; stacks: {selected['stack_id'].nunique()}/{pages['stack_id'].nunique()}")
    print(selected["kind"].value_counts().to_string())
    labels = pages.groupby("stack_id")["sst"].agg(lambda s: " ".join(sorted(set(s))))
    counts = selected.groupby("stack_id").size().reindex(labels.index, fill_value=0)
    print(pd.DataFrame({"stacks": labels.groupby(labels).size(),
        "with_email_%": counts.gt(0).groupby(labels).mean().mul(100).round(1),
        "email_pages_mean": counts.groupby(labels).mean().round(2)}).to_string())
    print(out / "email_pages.csv")
    print(out / "email_page_audit.csv")


if __name__ == "__main__":
    main()
