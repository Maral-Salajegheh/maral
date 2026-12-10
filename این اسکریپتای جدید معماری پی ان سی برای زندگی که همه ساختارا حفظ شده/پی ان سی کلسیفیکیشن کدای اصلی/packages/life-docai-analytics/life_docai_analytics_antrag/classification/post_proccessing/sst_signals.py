"""OCR text signals per stack for the SST rules: bAV / Unterstützungskasse (AMB / AMU), DÄV (AMD) and email (E00 / A01).

Streams the OCR cache of the batch once, marks per page which patterns match, and writes one row per stack with
the number of pages per signal and the cover pages (email or letter pages, MID:pdf page). Run datamatrix_signals
first: its cache tells which pages are AXA forms, and those are never cover pages. The report shows, per signal group, the share of stacks per SST that have the
signal and, when datamatrix_signals has run for the batch, how far the bAV signals reach the AMB/AMU stacks
without kzbAV.
"""

import argparse
import json
import re

import pandas as pd

from ..training.config import PipelineConfig
from .datamatrix import FORM_PATTERN, read_cache
from .datamatrix_signals import load_pages

# All patterns run on normalised text (lower case, umlauts folded, whitespace collapsed).
# Page signals: searched on the whole page. Technikblatt field labels are printed on every standard Technikblatt,
# so a field pattern always needs the value, not only the label.
PAGE_SIGNALS = {
    "routing_bav": r"routing ?: ?bav\b",
    # "durchf\w{0,2}hrungsweg": OCR reads ü also as "o" ("durchfohrungsweg")
    "dfw_direktversicherung": r"durchf\w{0,2}hrungsweg ?: ?direktversicherung",
    "dfw_unterstuetzungskasse": r"durchf\w{0,2}hrungsweg ?: ?unterstu(?:e)?tzungskasse",
    "vn_unterstuetzungskasse": r"unterstu(?:e)?tzungskasse axa e\. ?v",
    "finanzierung_ag": r"finanzierungsart ?: ?ag\b",
    "any_unterstuetzungskasse": r"unterstu(?:e)?tzungskasse",  # not for rules: 60 % of AMB and up to 27 % of A00
    # Antrag form title of a Rückdeckung for any U-Kasse, e.g. "u.di Unterstützungskasse für den Dienstleistungsbereich
    # e.V." (vn_unterstuetzungskasse only knows "Unterstützungskasse AXA e.V."). In rule amu_ocr (Maral): always AMU.
    "amu_rueckdeckung_ukasse": r"ruckdeckungsversicherung der .{0,40}unterstu(?:e)?tzungskasse",
    # bAV markers on the Antrag form and in the email, for AMB stacks whose Technikblatt cannot be read
    # A00 (old batch): form title and § 100 EStG 0.0 %, § 3 Nr. 63 up to 0.6 %, Entgeltumwandlung 0.5-1.2 %.
    "bav_form_direktversicherung": r"direktversicherung mit anwendung des",  # form title of the bAV Antrag
    # newer form title marked by the business: "bAV easyInvest als Direktversicherung nach § 3 Nr. 63 EStG".
    # Not for rules yet: measure on AMB / E00 / A01 first.
    "bav_als_direktversicherung": r"\bals ?direktversicherung",
    # OCR drops the spaces and the "§" and reads "100" as "1oo": "oder100estg", "5 1oo estg", "nachg3nr.63estg"
    "bav_estg_100": r"(?<!\d)1[0o]{2} ?estg",
    "bav_estg_3_63": r"(?<!\d)3 ?nr\.? ?63 ?estg",  # not for rules: anywhere in the text, also in E00 / AME / A01
    # § 3 Nr. 63 EStG only in the title of the bAV Antrag form: "Relax bAVRente Comfort / bAV easyInvest als
    # Direktversicherung nach § 3 Nr. 63 EStG", "Relax Rente Comfort / Direktversicherung nach § 3 Nr. 63 EStG",
    # "Direktversicherung mit Anwendung des § 3 Nr. 63 EStG". The product name is left out: the same product is also a
    # Rückdeckung (AMU). New batch, stacks with it: AMB 2006, AMU 27, A01 8, AME 8, AMD 5, E00 4.
    "bav_title_3_63": r"direktversicherung.{0,30}3 ?nr\.? ?63 ?estg",
    "bav_entgeltumwandlung": r"entgeltumwandlung",  # not for rules: up to 1.2 % of A00
    "daev_name": r"deutsche a(?:e)?rzteversicherung",
    "daev_gesellschaft": r"gesellschaft ?: ?da(?:e)?v\b",  # "DBV" (logo in AXA signatures) does not match
    # DÄV distribution: Deutsche Ärzte Finanz, apoFinanz, email domains of the DÄV
    # not for rules: 51-80 % of A00, the distribution names appear in standard texts of AXA forms
    "daev_vertrieb": r"deutsche a(?:e)?rzte ?finanz|a(?:e)?rzte-finanz|apo ?-?finanz|a(?:e)?rzteversicherung\.de",
    # DÄV distribution only as the email sender ([^:] stops at "Empfaenger:"), e.g. ...@aerzte-finanz.de
    "daev_sender": r"absender ?:[^:]{0,150}(?:a(?:e)?rzte-?finanz|a(?:e)?rzteversicherung|apo-?finanz)",
    "email_header": r"absender ?:.*empfa(?:e)?nger ?:",  # an email page; not an E00 signal by itself
    # title of the AXA Antrag form: an Antrag is in the stack even when no AXA01 code was read (rule a01_no_axa_form)
    # "antrag ?auf ?abschluss": OCR garbles the rest after the checkbox of the DÄV form; no_tb + DÄV stacks: AMD 153 of
    # 162 have it, A01 19 of 114.
    "antrag_form_text": r"antrag ?auf ?abschluss",
}
# Cover page: an email or a letter that comes with the documents (where the sender says what they send and why).
# An AXA form (AXA01 code on the page) is never a cover page. One of the three is enough.
COVER_PATTERNS = {
    # print header of the AXA mailbox
    "mailbox": re.compile(r"absender ?:.*empfa(?:e)?nger ?:|empfangen am ?:"),
    # letter: salutation and closing on the same page
    "letter": re.compile(r"sehr geehrte.*(?:freundlich(?:e|en)? gru|freundlich grusst)"),
}
# email header block: at least 3 of the 4 field labels on the page
EMAIL_FIELDS = [re.compile(p) for p in (r"\b(?:von|from) ?:", r"\b(?:gesendet|sent) ?:", r"\b(?:an|to) ?:",
                                        r"\b(?:betreff|subject) ?:")]
# Reply to an AXA Nachbearbeitung (A01): the AXA email or letter is quoted on the cover page, so the whole page is
# searched, not only the newest message. Subject line of the AXA email and the first sentence of the AXA letter.
NACHBEARBEITUNG_REPLY = re.compile(r"antragsbearbeitung an vm|nachbearbeitung zu einem von ihnen eingereichten")
# The newest message ends at the first "Von:" / "From:". When the text before it holds no greeting and no closing,
# it is only a print header and the first "Von:" starts the newest email itself: then it ends at the second one.
MESSAGE_MARKERS = re.compile(r"sehr geehrte|hallo|guten (?:tag|morgen)|\bliebe|\bgruss(?:e|en|t)?\b|\b(?:mfg|vg|lg)\b")
# quoted_chain: a quoted older email ("Von: ... Gesendet:"). Searched on every page: in long emails the quoted
# email often starts on the page after the email header.
QUOTED_CHAIN = r"\b(?:von|from) ?:.*\b(?:gesendet|sent) ?:"
# Phrases: only on the newest message of a cover page, so older emails in the chain do not count.
# reminder_phrase = any of the reminder phrases.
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
    # from A01 cover pages without the phrases above
    "sup_erganzt": r"\berganzt\b",  # "Gesundheitsfragen von VN ergänzt"
    "sup_wie_gewunscht": r"wie (?:von ihnen )?(?:gewunscht|angefordert)",  # "anbei wie von Ihnen gewünscht ..."
    "sup_veranlassung": r"weitere veranlassung",  # not for rules: also usual when a new Antrag is sent
}
QUOTE_START = re.compile(r"\b(?:von|from) ?:")
GROUPS = {
    "bAV / Unterstuetzungskasse (AMB / AMU)": ["routing_bav", "dfw_direktversicherung", "dfw_unterstuetzungskasse",
                                               "vn_unterstuetzungskasse", "finanzierung_ag", "any_unterstuetzungskasse",
                                               "amu_rueckdeckung_ukasse"],
    "bAV markers on the Antrag form and email (AMB)": ["bav_form_direktversicherung", "bav_als_direktversicherung",
                                                       "bav_estg_100", "bav_estg_3_63", "bav_title_3_63", "bav_entgeltumwandlung"],
    "DAEV (AMD)": ["daev_name", "daev_gesellschaft", "daev_vertrieb", "daev_sender"],
    "Email (E00 / A01)": ["email_header", "cover_page", "quoted_chain", "reminder_phrase", "supplement_phrase",
                          "nachbearbeitung_reply", "antrag_form_text"],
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


def newest_message(text):
    """Text up to the first "Von:" / "From:", or up to the second when the text before the first is only a header."""
    starts = [match.start() for match in QUOTE_START.finditer(text)]
    if starts and not MESSAGE_MARKERS.search(text[:starts[0]]):
        starts = starts[1:]
    return text[:starts[0]] if starts else text


def is_cover_page(text, has_form):
    """Email or letter page without an AXA form code."""
    if has_form:
        return False
    is_email = sum(bool(field.search(text)) for field in EMAIL_FIELDS) >= 3
    return is_email or any(pattern.search(text) for pattern in COVER_PATTERNS.values())


def page_flags(text, has_form):
    """All signals of one normalised page; the phrases stay False on pages that are not a cover page."""
    flags = {name: bool(pattern.search(text)) for name, pattern in PATTERNS.items()}
    flags["quoted_chain"] = bool(CHAIN_PATTERN.search(text))
    flags["cover_page"] = is_cover_page(text, has_form)
    flags["nachbearbeitung_reply"] = flags["cover_page"] and bool(NACHBEARBEITUNG_REPLY.search(text))
    top = newest_message(text) if flags["cover_page"] else ""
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


def form_pages(datamatrix_cache):
    """image_path of the pages with an AXA01 form code (from datamatrix_signals); empty when it has not run."""
    if not datamatrix_cache.exists():
        print(f"No Data Matrix cache at {datamatrix_cache}: AXA forms are not excluded from the cover pages")
    cache = read_cache(datamatrix_cache)
    return {path for path, texts in cache.items() if any(FORM_PATTERN.match(text) for text in texts)}


def page_signals(ocr_path, paths, forms):
    """{image_path: {signal: bool}} for the pages in paths; the texts are never held in memory."""
    return {path: page_flags(normalise(text), path in forms) for path, text in ocr_rows(ocr_path, paths)}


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
    table.insert(4, "cover_pages", grouped.apply(cover_page_locations))
    return table.reset_index()[["mids", "stack_id", *table.columns[1:]]]


def cover_page_locations(stack):
    """MID:pdf page of the cover pages, to open them in the original PDF."""
    cover = stack[stack["cover_page"]]
    return " ".join(cover["masterindex_id"] + ":" + cover["pdf_page_number"])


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
    forms = form_pages(config.classification_output / "datamatrix_texts.jsonl")
    flags = page_signals(config.ocr_text_file, set(pages["image_path"]), forms)
    table = stack_signals(pages, flags)
    report(table, config, out_dir / "stack_signals.csv")
    if args.samples:
        samples = email_samples(table, pages, flags, config.ocr_text_file, args.samples)
        samples.to_csv(out_dir / "email_samples.csv", index=False)
        print(f"email samples (personal data): {samples['group'].value_counts().to_dict()} -> {out_dir / 'email_samples.csv'}")


if __name__ == "__main__":
    main()
