"""SST per stack from the Data Matrix status (datamatrix_decode) and the OCR signals (sst_signals).

Rules run in order; the first that fires decides. A stack where no rule fires is a normal stack (A00), whose
documents and page classes come from the model. Writes one row per stack with the predicted SST and the rule
that fired, and prints the true SST against the predicted SST.

Run datamatrix_decode and sst_signals for the batch first.
"""

import argparse

import pandas as pd

import json

from ..training.config import PipelineConfig

NORMAL_SSTS = {"A00", "G07", "MAD"}
STATUS_COLUMNS = ["stack_id", "tb_status_before_fallback", "forms", "kzbAV", "mandantId"]
# OCR signals per rule. Only signals that are 0 (or near 0) on the A00 stacks of the old batch are used.
E00_SIGNALS = ["rem_erinner", "rem_bearbeitungsstand", "rem_keine_police", "rem_keine_rueckmeldung"]
A01_SIGNALS = ["sup_erganzend", "sup_fehlend", "sup_weitere_unterlagen", "sup_nachtraglich"]  # not "nachbearbeitung"
AMU_SIGNALS = ["dfw_unterstuetzungskasse", "vn_unterstuetzungskasse"]
AMB_SIGNALS = ["routing_bav", "dfw_direktversicherung", "bav_form_direktversicherung", "bav_estg_100"]
DAEV_SIGNALS = ["daev_name", "daev_gesellschaft", "daev_sender"]  # not daev_vertrieb: 51-80 % of A00
BROKEN = {"broken", "no_tb"}  # before the fallback: closer to what SmartFIX reads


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
# Business order (Maral): E00 and A01 win over AMB/AMU; AMU over AMB; AOR last (no rule yet: needs a lookup).
# For bAV the Data Matrix (kzbAV) decides when it was read, the OCR only when it was not.
# a01_no_axa_form is our own structural rule, not a business rule, so it runs after AMB/AMU.
RULES = [
    ("e00_phrase", lambda row: any_signal(row, E00_SIGNALS), "E00"),
    ("a01_phrase", lambda row: any_signal(row, A01_SIGNALS), "A01"),
    ("amu_datamatrix", lambda row: "RUECKDECK_UK" in row["kzbAV"], "AMU"),
    ("amb_datamatrix", lambda row: "DIREKT" in row["kzbAV"], "AMB"),
    ("amu_ocr", lambda row: no_kzbav(row) and any_signal(row, AMU_SIGNALS), "AMU"),
    ("amb_ocr", lambda row: no_kzbav(row) and any_signal(row, AMB_SIGNALS), "AMB"),
    ("a01_no_axa_form", lambda row: row["email_header"] > 0 and row["forms"] == "", "A01"),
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


def report(result, output):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    result.to_csv(output, index=False)
    print("\nTrue SST (rows) against predicted SST (columns), stacks")
    print(pd.crosstab(result["true_sst"], result["predicted_sst"], margins=True).to_string())
    print("\nRule that decided, per true SST")
    print(pd.crosstab(result["true_sst"], result["rule"]).to_string())
    print("\nScores on this batch (precision depends on the SST mix of the batch)")
    score_table = scores(result)
    print(score_table.to_string())

    score_path = output.with_name("sst_scores.json")
    score_path.write_text(
        json.dumps(
            score_table.reset_index().to_dict(orient="records"),
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(f"Scores saved to: {score_path}")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args()

    config = PipelineConfig(batch_id=args.batch_id)
    out_dir = config.results_dir / "sst_rules"
    out_dir.mkdir(parents=True, exist_ok=True)
    report(predict(load_stacks(config)), out_dir / "stack_sst.csv")


if __name__ == "__main__":
    main()