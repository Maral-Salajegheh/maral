"""OCR text signals per stack for the SST rules: bAV / Unterstützungskasse (AMB / AMU), DÄV (AMD) and email (E00 / A01).

Streams the OCR cache of the batch once, marks per page which patterns match, and writes one row per stack with
the number of pages per signal. The report shows, per signal group, the share of stacks per SST that have the
signal and, when datamatrix_signals has run for the batch, how far the bAV signals reach the AMB/AMU stacks
without kzbAV.
"""

import argparse
import json
import re

import pandas as pd

from ..training.config import PipelineConfig
from .datamatrix_signals import load_pages

# All patterns run on normalised text (lower case, umlauts folded, whitespace collapsed).
# Page signals: searched on the whole page. Technikblatt field labels are printed on every standard Technikblatt,
# so a field pattern always needs the value, not only the label.
PAGE_SIGNALS = {
    "routing_bav": r"routing ?: ?bav\b",
    "dfw_direktversicherung": r"durchfu(?:e)?hrungsweg ?: ?direktversicherung",
    "dfw_unterstuetzungskasse": r"durchfu(?:e)?hrungsweg ?: ?unterstu(?:e)?tzungskasse",
    "vn_unterstuetzungskasse": r"unterstu(?:e)?tzungskasse axa e\. ?v",
    "finanzierung_ag": r"finanzierungsart ?: ?ag\b",
    "any_unterstuetzungskasse": r"unterstu(?:e)?tzungskasse",  # not for rules: 60 % of AMB and up to 27 % of A00
    # bAV markers on the Antrag form and in the email, for AMB stacks whose Technikblatt cannot be read
    # A00 (old batch): form title and § 100 EStG 0.0 %, § 3 Nr. 63 up to 0.6 %, Entgeltumwandlung 0.5-1.2 %.
    "bav_form_direktversicherung": r"direktversicherung mit anwendung des",  # form title of the bAV Antrag
    "bav_estg_100": r"(?:§|\$|s) ?100 estg",
    "bav_estg_3_63": r"(?:§|\$|s) ?3 nr\.? ?63 estg",  # not for rules: also in A00 and E00
    "bav_entgeltumwandlung": r"entgeltumwandlung",  # not for rules: up to 1.2 % of A00
    "daev_name": r"deutsche a(?:e)?rzteversicherung",
    "daev_gesellschaft": r"gesellschaft ?: ?da(?:e)?v\b",  # "DBV" (logo in AXA signatures) does not match
    # DÄV distribution: Deutsche Ärzte Finanz, apoFinanz, email domains of the DÄV
    # not for rules: 51-80 % of A00, the distribution names appear in standard texts of AXA forms
    "daev_vertrieb": r"deutsche a(?:e)?rzte ?finanz|a(?:e)?rzte-finanz|apo ?-?finanz|a(?:e)?rzteversicherung\.de",
    # DÄV distribution only as the email sender ([^:] stops at "Empfaenger:"), e.g. ...@aerzte-finanz.de
    "daev_sender": r"absender ?:[^:]{0,150}(?:a(?:e)?rzte-?finanz|a(?:e)?rzteversicherung|apo-?finanz)",
    "email_header": r"absender ?:.*empfa(?:e)?nger ?:",  # an email page; not an E00 signal by itself
}
# quoted_chain: a quoted older email ("Von: ... Gesendet:"). Searched on every page: in long emails the quoted
# email often starts on the page after the email header.
QUOTED_CHAIN = r"\b(?:von|from) ?:.*\b(?:gesendet|sent) ?:"
# Phrases: only on the newest email of an email page (the text before the first quoted "Von:" / "From:"),
# so older emails in the chain do not count. reminder_phrase = any of the reminder phrases.
REMINDER_PHRASES = {
    "rem_noch_mal": r"noch ?mal",
    "rem_erneut": r"erneut",
    "rem_nicht_auffindbar": r"nicht auffindbar",
    "rem_wann_wird": r"wann wird",
    "rem_erinner": r"erinner",
    "rem_sachstand": r"sachstand",
    "rem_bereits_gesendet": r"bereits .{0,40}(?:zugesandt|ubersandt|ubermittelt|gesendet|eingereicht|zugestellt)",
    # status questions, from E00 emails without "erinnern"
    "rem_bearbeitungsstand": r"bearbeitungsstand",
    "rem_keine_police": r"keine police|fehlt (?:uns )?noch (?:wie vor )?die police|bereits policiert",
    "rem_keine_rueckmeldung": r"keine ru(?:e)?ckmeldung",
}
# Supplementary documents (A01), from A01 emails. "nachbearbeitung" also appears in some E00 emails.
SUPPLEMENT_PHRASES = {
    "sup_nachbearbeitung": r"nachbearbeitung",
    "sup_erganzend": r"erganz(?:ende|ten) (?:angaben|unterlage)",
    "sup_fehlend": r"(?:noch )?fehlende(?:n)? (?:unterlagen|dokumente|technikbl|seite|unterschrift)|noch fehlend",
    "sup_weitere_unterlagen": r"(?:weitere|angeforderten|benotigten) (?:unterlagen|dokumente)",
    "sup_nachtraglich": r"nachtraglich|nachgereicht|nachreich",
}
QUOTE_START = re.compile(r"\b(?:von|from) ?:")
GROUPS = {
    "bAV / Unterstuetzungskasse (AMB / AMU)": ["routing_bav", "dfw_direktversicherung", "dfw_unterstuetzungskasse",
                                               "vn_unterstuetzungskasse", "finanzierung_ag", "any_unterstuetzungskasse"],
    "bAV markers on the Antrag form and email (AMB)": ["bav_form_direktversicherung", "bav_estg_100", "bav_estg_3_63",
                                                       "bav_entgeltumwandlung"],
    "DAEV (AMD)": ["daev_name", "daev_gesellschaft", "daev_vertrieb", "daev_sender"],
    "Email (E00 / A01)": ["email_header", "quoted_chain", "reminder_phrase", "supplement_phrase"],
    "Reminder phrases, each (E00)": list(REMINDER_PHRASES),
    "Supplement phrases, each (A01)": list(SUPPLEMENT_PHRASES),
}
ALL_SIGNALS = [name for names in GROUPS.values() for name in names]
BAV_SIGNALS = ["routing_bav", "dfw_direktversicherung", "dfw_unterstuetzungskasse", "vn_unterstuetzungskasse"]
BAV_FORM_SIGNALS = ["bav_form_direktversicherung", "bav_estg_100"]
NORMAL_SSTS = {"A00", "G07", "MAD"}
# Stacks whose newest email is exported for reading (--samples per group).
SAMPLE_GROUPS = {
    "A01": lambda t: t["sst"].eq("A01"),
    "E00_without_reminder_phrase": lambda t: t["sst"].eq("E00") & t["reminder_phrase"].eq(0),
    "A00_with_reminder_phrase": lambda t: t["sst"].str.split().map(NORMAL_SSTS.issuperset) & t["reminder_phrase"].gt(0),
}
PATTERNS = {name: re.compile(pattern) for name, pattern in PAGE_SIGNALS.items()}
CHAIN_PATTERN = re.compile(QUOTED_CHAIN)
REMINDER_PATTERNS = {name: re.compile(pattern) for name, pattern in REMINDER_PHRASES.items()}
SUPPLEMENT_PATTERNS = {name: re.compile(pattern) for name, pattern in SUPPLEMENT_PHRASES.items()}
FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})


def normalise(text):
    return re.sub(r"\s+", " ", text.lower().translate(FOLD))


def top_email(text):
    """The newest email of an email page: the text before the first quoted "Von:" / "From:"."""
    match = QUOTE_START.search(text)
    return text[:match.start()] if match else text


def page_flags(text):
    """All signals of one normalised page; the phrases stay False on pages without an email header."""
    flags = {name: bool(pattern.search(text)) for name, pattern in PATTERNS.items()}
    flags["quoted_chain"] = bool(CHAIN_PATTERN.search(text))
    top = top_email(text) if flags["email_header"] else ""
    reminders = {name: bool(pattern.search(top)) for name, pattern in REMINDER_PATTERNS.items()}
    supplements = {name: bool(pattern.search(top)) for name, pattern in SUPPLEMENT_PATTERNS.items()}
    flags.update(reminders)
    flags.update(supplements)
    flags["reminder_phrase"] = any(reminders.values())
    flags["supplement_phrase"] = any(supplements.values())
    return flags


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


def page_signals(ocr_path, paths):
    """{image_path: {signal: bool}} for the pages in paths; the texts are never held in memory."""
    return {path: page_flags(normalise(text)) for path, text in ocr_rows(ocr_path, paths)}


def stack_signals(pages, flags):
    """One row per stack: MIDs, SSTs, pages, pages with OCR and the number of pages per signal."""
    page_table = pd.DataFrame.from_dict(flags, orient="index").rename_axis("image_path").reset_index()
    merged = pages.merge(page_table.assign(ocr=True), on="image_path", how="left")
    merged[ALL_SIGNALS + ["ocr"]] = merged[ALL_SIGNALS + ["ocr"]].fillna(False).astype(bool)
    grouped = merged.groupby("stack_id")
    table = grouped[ALL_SIGNALS].sum()
    table.insert(0, "mids", grouped["masterindex_id"].agg(lambda s: " ".join(dict.fromkeys(s))))
    table.insert(1, "sst", grouped["sst"].agg(lambda s: " ".join(sorted(set(s)))))
    table.insert(2, "pages", grouped.size())
    table.insert(3, "ocr_pages", grouped["ocr"].sum())
    return table.reset_index()[["mids", "stack_id", *table.columns[1:]]]


def share_per_sst(table, names):
    """Percent of stacks per SST with at least one page that has the signal."""
    share = (table[names] > 0).groupby(table["sst"]).mean().mul(100).round(1)
    return share.assign(stacks=table.groupby("sst").size())


def bav_coverage(table, status_path):
    """AMB/AMU stacks: kzbAV from the Data Matrix, the Technikblatt bAV signals and the form/email bAV markers."""
    status = pd.read_csv(status_path, dtype=str, usecols=["stack_id", "kzbAV"])
    rows = table.merge(status, on="stack_id", how="left")
    rows = rows[rows["sst"].isin(["AMB", "AMU"])]
    kzbav = rows["kzbAV"].fillna("").ne("").rename("kzbAV_read")
    tb_signal = (rows[BAV_SIGNALS] > 0).any(axis=1).rename("ocr_bav_signal")
    form_signal = (rows[BAV_FORM_SIGNALS] > 0).any(axis=1).rename("form_bav_marker")
    return pd.crosstab([rows["sst"], kzbav, tb_signal], form_signal)


def sample_stacks(table, size, seed=13):
    """Up to size random stacks per SAMPLE_GROUPS group."""
    picks = []
    for group, select in SAMPLE_GROUPS.items():
        chosen = table[select(table)]
        chosen = chosen.sample(min(size, len(chosen)), random_state=seed)
        picks.append(chosen.assign(group=group)[["group", "mids", "stack_id", "sst"]])
    return pd.concat(picks, ignore_index=True)


def email_samples(table, pages, flags, ocr_path, size):
    """First email page of the sampled stacks: MID:pdf page and its raw OCR text (first 2000 characters)."""
    picks = sample_stacks(table, size)
    is_email = pages["image_path"].map(lambda path: flags.get(path, {}).get("email_header", False))
    first = pages[is_email & pages["stack_id"].isin(picks["stack_id"])].drop_duplicates("stack_id")
    texts = dict(ocr_rows(ocr_path, set(first["image_path"])))
    first = first.assign(page=first["masterindex_id"] + ":" + first["pdf_page_number"],
                         text=first["image_path"].map(texts).str[:2000])
    return picks.merge(first[["stack_id", "page", "text"]], on="stack_id", how="left")


def report(table, config, output):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    table.to_csv(output, index=False)
    print(f"stacks: {len(table)}  pages without OCR: {(table['pages'] - table['ocr_pages']).sum()}")
    for title, names in GROUPS.items():
        print(f"\n{title}: share of stacks with the signal, per SST (%)")
        print(share_per_sst(table, names).to_string())
    status_path = config.results_dir / "datamatrix" / "tb_stack_status.csv"
    if status_path.exists():
        print("\nAMB / AMU: kzbAV, Technikblatt bAV signals and form/email bAV markers (stacks)")
        print(bav_coverage(table, status_path).to_string())
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--limit-stacks", type=int, help="first N stacks (smoke runs)")
    parser.add_argument("--samples", type=int, default=30,
                        help="stacks per sample group whose email text is exported for reading; 0 = none")
    args = parser.parse_args()

    config = PipelineConfig(batch_id=args.batch_id)
    out_dir = config.results_dir / "sst_signals"
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = load_pages(config, args.limit_stacks)
    flags = page_signals(config.ocr_text_file, set(pages["image_path"]))
    table = stack_signals(pages, flags)
    report(table, config, out_dir / "stack_signals.csv")
    if args.samples:
        samples = email_samples(table, pages, flags, config.ocr_text_file, args.samples)
        samples.to_csv(out_dir / "email_samples.csv", index=False)
        print(f"email samples (personal data): {samples['group'].value_counts().to_dict()} -> {out_dir / 'email_samples.csv'}")


if __name__ == "__main__":
    main()
