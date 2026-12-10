"""SST per stack from the Data Matrix status (datamatrix_signals) and the OCR signals (sst_signals).

Rules run in order; the first that fires decides. A stack where no rule fires is a normal stack (A00), whose
documents and page classes come from the model. Writes one row per stack with the predicted SST and the rule
that fired, and prints the true SST against the predicted SST.

Stacks with an SST of EXCLUDED_SSTS (AOR for now) are left out. Run datamatrix_signals and sst_signals for the
batch first.
"""

import argparse
from pathlib import Path

import pandas as pd

from ..training.config import PipelineConfig

NORMAL_SSTS = {"A00", "G07", "MAD"}
STATUS_COLUMNS = ["stack_id", "tb_status_before_fallback", "forms", "kzbAV", "mandantId"]
# OCR signals per rule. Only signals that are 0 (or near 0) on the A00 stacks of the old batch are used.
E00_SIGNALS = ["rem_erinner", "rem_bearbeitungsstand", "rem_keine_police", "rem_keine_rueckmeldung"]
# not "nachbearbeitung" alone (also in E00); nachbearbeitung_reply = the AXA Nachbearbeitung quoted on a cover page
A01_SIGNALS = ["sup_erganzend", "sup_fehlend", "sup_weitere_unterlagen", "sup_nachtraglich", "sup_erganzt",
               "sup_wie_gewunscht", "nachbearbeitung_reply"]
# amu_rueckdeckung_ukasse: Antrag title "Rückdeckungsversicherung der <any> Unterstützungskasse" (e.g. u.di)
AMU_SIGNALS = ["dfw_unterstuetzungskasse", "vn_unterstuetzungskasse", "amu_rueckdeckung_ukasse"]
# bav_title_3_63 (Maral): "§ 3 Nr. 63 EStG" only in the title of the newer bAV Antrag form ("... als
# Direktversicherung nach § 3 Nr. 63 EStG"); anywhere in the text (bav_estg_3_63) it made 265 E00/AME/A01 AMB.
AMB_SIGNALS = ["routing_bav", "dfw_direktversicherung", "bav_form_direktversicherung", "bav_estg_100", "bav_title_3_63"]
DAEV_SIGNALS = ["daev_name", "daev_gesellschaft", "daev_sender"]  # not daev_vertrieb: 51-80 % of A00
BROKEN = {"broken", "no_tb"}  # before the fallback: closer to what SmartFIX reads
# SSTs left out for now (stacks that hold one of them are neither predicted nor scored).
# AOR: no rule yet, it needs a lookup in AMA. Remove it here once that rule exists.
EXCLUDED_SSTS = {"AOR"}


def any_signal(row, names):
    return any(row[name] > 0 for name in names)


def no_kzbav(row):
    """The Data Matrix gives no bAV value (Technikblatt broken or missing): only then the OCR decides."""
    return row["kzbAV"] == ""


def is_daev(row):
    """DÄV: mandantId from the Data Matrix when it was read, otherwise the OCR signals."""
    if row["mandantId"]:
        return "DAEV" in row["mandantId"]
    return any_signal(row, DAEV_SIGNALS)


def ame_or_amd(row):
    return "AMD" if is_daev(row) else "AME"


# (rule, condition, SST or function giving the SST); the first rule that fires decides.
# Business rule (Maral, always): a broken Technikblatt together with DÄV is AMD; no rule runs before it. Only
# "broken": with "no_tb" it also took A01/E00 of DÄV customers (A01 recall 0.751 -> 0.677, AMD precision 0.755 ->
# 0.662). A no_tb + DÄV stack still becomes AMD in tb_broken_or_missing when no other rule fires; an Antrag form
# (antrag_form_text) keeps it out of a01_no_axa_form.
# Then: the bAV value decides, from the Data Matrix (kzbAV) and, when it gave none, from
# the OCR bAV signals. Of 44 stacks with kzbAV and of 30 stacks with only OCR bAV signals where an E00/A01 phrase
# decided before, 71 were AMB/AMU and 3 A01 (e.g. "wird nachgereicht" in a Neuantrag email). Then E00 and A01;
# AMU over AMB; AOR last (no rule yet: needs a lookup).
# a01_no_axa_form is our own structural rule, not a business rule, so it runs after AMB/AMU: an email, no AXA01
# form code and no Antrag form title in the OCR (an AXA01 code that was not read must not make an Antrag an A01).
RULES = [
    ("amd_broken_daev", lambda row: row["tb_status_before_fallback"] == "broken" and is_daev(row), "AMD"),
    ("amu_datamatrix", lambda row: "RUECKDECK_UK" in row["kzbAV"], "AMU"),
    ("amb_datamatrix", lambda row: "DIREKT" in row["kzbAV"], "AMB"),
    ("amu_ocr", lambda row: no_kzbav(row) and any_signal(row, AMU_SIGNALS), "AMU"),
    ("amb_ocr", lambda row: no_kzbav(row) and any_signal(row, AMB_SIGNALS), "AMB"),
    ("e00_phrase", lambda row: any_signal(row, E00_SIGNALS), "E00"),
    ("a01_phrase", lambda row: any_signal(row, A01_SIGNALS), "A01"),
    ("a01_no_axa_form", lambda row: row["email_header"] > 0 and row["forms"] == "" and row["antrag_form_text"] == 0,
     "A01"),
    ("tb_broken_or_missing", lambda row: row["tb_status_before_fallback"] in BROKEN, ame_or_amd),
]


def decide(row):
    """(SST, rule) of the first rule that fires; (A00, none) for a normal stack."""
    for rule, condition, sst in RULES:
        if condition(row):
            return (sst(row) if callable(sst) else sst), rule
    return "A00", "none"


def true_sst(sst):
    """A00 for a normal stack, the special SST when there is one, 'multi' for several special SSTs."""
    special = {s for s in sst.split() if s not in NORMAL_SSTS}
    if not special:
        return "A00"
    return special.pop() if len(special) == 1 else "multi"


def load_stacks(config):
    signals = pd.read_csv(config.results_dir / "sst_signals" / "stack_signals.csv", dtype={"stack_id": str})
    status = pd.read_csv(config.results_dir / "datamatrix" / "tb_stack_status.csv", dtype=str, usecols=STATUS_COLUMNS)
    return signals.merge(status.fillna(""), on="stack_id", how="left", validate="one_to_one").fillna({"forms": "", "kzbAV": "", "mandantId": ""})


def without_excluded(stacks):
    """Drops the stacks that hold an SST of EXCLUDED_SSTS (also mixed stacks, e.g. 'AOR E00')."""
    excluded = stacks["sst"].str.split().map(lambda ssts: bool(EXCLUDED_SSTS & set(ssts)))
    print(f"left out ({' '.join(sorted(EXCLUDED_SSTS))}): {excluded.sum()} of {len(stacks)} stacks")
    return stacks[~excluded]


def predict(stacks):
    decided = [decide(row) for row in stacks.to_dict("records")]
    result = stacks[["mids", "stack_id", "sst"]].copy()
    result["true_sst"] = result["sst"].map(true_sst)
    result["predicted_sst"] = [sst for sst, _ in decided]
    result["rule"] = [rule for _, rule in decided]
    return result


def scores(result):
    """Per SST: stacks, predicted, correct, recall and precision on this batch."""
    labels = sorted(set(result["true_sst"]) | set(result["predicted_sst"]))
    correct = result["true_sst"].eq(result["predicted_sst"])
    rows = []
    for label in labels:
        truth, pred = result["true_sst"].eq(label), result["predicted_sst"].eq(label)
        hit = (truth & correct).sum()
        rows.append({"sst": label, "stacks": truth.sum(), "predicted": pred.sum(), "correct": hit,
                     "recall": round(hit / max(truth.sum(), 1), 3), "precision": round(hit / max(pred.sum(), 1), 3)})
    return pd.DataFrame(rows).set_index("sst")


def with_fixed_labels(result, fixes_path):
    """true_sst replaced by fixed_sst for the stacks the business corrected (CSV: stack_id, fixed_sst)."""
    fixes = pd.read_csv(fixes_path, dtype=str, usecols=["stack_id", "fixed_sst"]).set_index("stack_id")["fixed_sst"]
    fixed = result.copy()
    fixed["true_sst"] = fixed["stack_id"].map(fixes).fillna(fixed["true_sst"])
    print(f"\nlabel fixes ({fixes_path.name}): {fixed['true_sst'].ne(result['true_sst']).sum()} stacks changed")
    return fixed


def report_fixed(result, fixes_path, output):
    """Second score table with the corrected labels; the Snowflake labels in stack_sst.csv stay as they are."""
    table = scores(with_fixed_labels(result, fixes_path))
    print("Scores with the corrected labels")
    print(table.to_string())
    scores_path = output.with_name("sst_scores_fixed_labels.json")
    table.to_json(scores_path, orient="index", indent=2)
    print(scores_path)


def report(result, output):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    result.to_csv(output, index=False)
    print("\nTrue SST (rows) against predicted SST (columns), stacks")
    print(pd.crosstab(result["true_sst"], result["predicted_sst"], margins=True).to_string())
    print("\nRule that decided, per true SST")
    print(pd.crosstab(result["true_sst"], result["rule"]).to_string())
    table = scores(result)
    print("\nScores on this batch (precision depends on the SST mix of the batch)")
    print(table.to_string())
    scores_path = output.with_name("sst_scores.json")
    table.to_json(scores_path, orient="index", indent=2)
    print(output)
    print(scores_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--label-fixes", type=Path,
                        help="CSV with stack_id, fixed_sst: labels the business corrected; adds a second score table")
    args = parser.parse_args()

    config = PipelineConfig(batch_id=args.batch_id)
    out_dir = config.results_dir / "sst_rules"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = predict(without_excluded(load_stacks(config)))
    report(result, out_dir / "stack_sst.csv")
    if args.label_fixes:
        report_fixed(result, args.label_fixes, out_dir / "stack_sst.csv")


if __name__ == "__main__":
    main()
