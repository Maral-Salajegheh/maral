# SST rules and signals, category Antrag

Status: 07.12.2026. Code in `classification/post_processing/`: `sst_rules.py` (rules), `sst_signals.py` (OCR signals),
`datamatrix_signals.py` (Data Matrix signals), `datamatrix.py` (Data Matrix reading and decoding).

---

## 1. How the SST is decided

- The decision unit is the **stack**: 99.1 % of the stacks with a special SST are one single document.
- The rules run **in this order**; the first rule that fires gives the SST of the whole stack.
- If no rule fires, the stack is a normal stack: the model gives the document boundaries and the page classes
  (A00, G07, MAD, TB0 inside A00).

| # | Rule | SST | Source | Fires when |
|---|---|---|---|---|
| 1 | `amu_datamatrix` | AMU | Data Matrix | `kzbAV` contains `RUECKDECK_UK` |
| 2 | `amb_datamatrix` | AMB | Data Matrix | `kzbAV` contains `DIREKT` |
| 3 | `amu_ocr` | AMU | OCR | `kzbAV` is empty **and** a U-Kasse signal (section 3.3) |
| 4 | `amb_ocr` | AMB | OCR | `kzbAV` is empty **and** a bAV signal (section 3.4) |
| 5 | `e00_phrase` | E00 | OCR | a reminder phrase in the newest message of a cover page (section 3.1) |
| 6 | `a01_phrase` | A01 | OCR | a supplement phrase in the newest message of a cover page, or a quoted AXA Nachbearbeitung (section 3.2) |
| 7 | `a01_no_axa_form` | A01 | structure | an email page **and** no AXA form number (`forms` empty) **and** no Antrag form title in the OCR (`antrag_form_text`: `antrag auf abschluss eines versicherungsvertrag`) |
| 8 | `tb_broken_or_missing` | AMD / AME | Data Matrix (+ OCR for DÄV) | Technikblatt `broken` or `no_tb` before the fallback; **AMD** if DÄV (section 3.5), else **AME** |
| – | `none` | A00 | model | no rule fired |

**Order (business, Maral / Nina):** the bAV value decides first, from the Data Matrix (`kzbAV`, rules 1-2) and, when it gave none, from the OCR bAV signals (rules 3-4). Of 44 stacks with `kzbAV` and 30 stacks with only OCR bAV signals where an E00/A01 phrase decided before, 71 were AMB/AMU and 3 A01 (e.g. "Der Gesellschafterbeschluss wird zeitnah nachgereicht" in a Neuantrag email). Then E00 and A01; AMU wins over AMB; AOR has the lowest priority.
**Rule 7** is our own structural rule, not a business rule; it runs after AMB/AMU.

**No rule yet:**

| SST | Why |
|---|---|
| AOR | needs a lookup: is an identical Antrag already in the system? |
| AMW | rule struck out by Nina |
| LNS | out of scope for now |

**Left out for now:** stacks that hold AOR (also mixed stacks such as `AOR E00`) are dropped in `sst_rules.py`
(`EXCLUDED_SSTS`): they are neither predicted nor scored. Remove AOR there once the AMA lookup rule exists.
In production these stacks still come in and get another SST until then.

---

## 2. Data Matrix signals (`datamatrix_signals.py`)

Read with zxing on every page of the stack. A stack can hold several Technikblätter: the AXA03 pages are split into
one Technikblatt per run of consecutive PDF pages of the same MID (`tb_count`), and each is checked on its own.

| Signal | Meaning |
|---|---|
| `kzbAV` | from the intact Technikblätter only; field `kzbAV` in the XML of container `0000000103`: `DIREKT` (bAV, AMB) or `RUECKDECK_UK` (Rückdeckung / U-Kasse, AMU) |
| `mandantId` | field `mandantId` in container `0000000103`: `DAEV` or `ALV` |
| `forms` | AXA form numbers from the small `AXA01` codes, pattern `^AXA01(D\d{8})` |
| `tb_status_before_fallback` | Technikblatt status from zxing on the normal image only (used by rule 8) |
| `tb_status` | the same after the fallback (contrast, sharpen, 2x upscale); kept for comparison |

**Technikblatt status** per Technikblatt (same logic as `tbCheckDocClassForContainer` in `AXATechnikblatt.spl`):

| Status | Condition |
|---|---|
| `intact` | containers `0000000102` and `0000000103` both complete |
| `broken` | a Technikblatt is there (AXA03 chunks or a TB form) but 102 or 103 is incomplete |
| `no_tb` | no AXA03 chunk and no TB form number |
| `unknown` | conflicting chunks inside one Technikblatt or a payload that does not open |

**Stack status:** `broken` if one Technikblatt is broken, `intact` if all are intact, otherwise `unknown`;
without AXA03 chunks `no_tb` or `broken` (TB form only). Several values of a field (two intact Technikblätter) are joined with `|`.

TB form numbers: `D21011325`, `D21011326`, `D21012001`.

---

## 3. OCR signals (`sst_signals.py`)

**Normalisation before matching:** lower case, `ä→a`, `ö→o`, `ü→u`, `ß→ss`, all whitespace collapsed to one space.
The patterns below are written for this normalised text.

**Cover page** (`cover_page`, listed as `MID:pdf_page` in the column `cover_pages`): an email or letter page
**without an AXA01 form code** (from the Data Matrix cache) that has one of:

```
mailbox   absender ?:.*empfa(?:e)?nger ?:|empfangen am ?:
email     at least 3 of: \b(?:von|from) ?:   \b(?:gesendet|sent) ?:   \b(?:an|to) ?:   \b(?:betreff|subject) ?:
letter    sehr geehrte.*(?:freundlich(?:e|en)? gru|freundlich grusst)
```

**Newest message:** the phrases (3.1, 3.2) are searched only on cover pages, and only in the text before the first
`\b(?:von|from) ?:`, so older emails in the chain do not count. When the text before it has no greeting and no
closing (`sehr geehrte|hallo|guten (?:tag|morgen)|\bliebe|\bgruss(?:e|en|t)?\b|\b(?:mfg|vg|lg)\b`), it is only a print
header and the newest email starts with that `Von:`: then the text up to the second `Von:` is used.

`email_header` (`absender ?:.*empfa(?:e)?nger ?:`) is still counted, for rule 7.

### 3.1 E00: reminder phrases

| Signal | Pattern | In `e00_phrase` |
|---|---|---|
| `rem_erinner` | `erinner` | yes |
| `rem_bearbeitungsstand` | `bearbeitungsstand` | yes |
| `rem_keine_police` | `keine police\|fehlt (?:uns )?noch (?:wie vor )?die police\|bereits policiert` | yes |
| `rem_keine_rueckmeldung` | `keine ru(?:e)?ckmeldung` | yes |
| `rem_noch_mal` | `noch ?mal` | no |
| `rem_erneut` | `erneut` | no |
| `rem_nicht_auffindbar` | `nicht auffindbar` | no |
| `rem_wann_wird` | `wann wird` | no |
| `rem_sachstand` | `sachstand` | no |
| `rem_bereits_gesendet` | `bereits .{0,40}(?:zugesandt\|ubersandt\|ubermittelt\|gesendet\|eingereicht\|zugestellt)` | no |

### 3.2 A01: supplement phrases

| Signal | Pattern | In `a01_phrase` |
|---|---|---|
| `sup_erganzend` | `erganz(?:ende\|ten) (?:angaben\|unterlage)` | yes |
| `sup_fehlend` | `(?:noch )?fehlende(?:n)? (?:unterlagen\|dokumente\|technikbl\|seite\|unterschrift)\|noch fehlend` | yes |
| `sup_weitere_unterlagen` | `(?:weitere\|angeforderten\|benotigten) (?:unterlagen\|dokumente)` | yes |
| `sup_nachtraglich` | `nachtraglich\|nachgereicht\|nachreich` | yes |
| `sup_erganzt` | `\berganzt\b` | yes |
| `sup_wie_gewunscht` | `wie (?:von ihnen )?(?:gewunscht\|angefordert)` | yes |
| `nachbearbeitung_reply` | `antragsbearbeitung an vm\|nachbearbeitung zu einem von ihnen eingereichten`, on the **whole** cover page (the AXA Nachbearbeitung is quoted) | yes |
| `sup_veranlassung` | `weitere veranlassung` | no: also usual when a new Antrag is sent |
| `sup_nachbearbeitung` | `nachbearbeitung` | no |

### 3.3 AMU: Unterstützungskasse (whole page)

In `amu_ocr` (Maral: a Rückdeckung for a U-Kasse is always AMU): `amu_rueckdeckung_ukasse` = `ruckdeckungsversicherung der .{0,40}unterstu(?:e)?tzungskasse` (Antrag title, any U-Kasse, e.g. u.di). New batch: AMU 41 %, AMB 1.1 % (24 stacks labelled AMB, 18 of them with `kzbAV = RUECKDECK_UK`: question to Nina).

| Signal | Pattern | In `amu_ocr` |
|---|---|---|
| `dfw_unterstuetzungskasse` | `durchf\w{0,2}hrungsweg ?: ?unterstu(?:e)?tzungskasse` | yes |
| `vn_unterstuetzungskasse` | `unterstu(?:e)?tzungskasse axa e\. ?v` | yes |
| `any_unterstuetzungskasse` | `unterstu(?:e)?tzungskasse` | no |

### 3.4 AMB: bAV (whole page)

| Signal | Pattern | Where it is printed | In `amb_ocr` |
|---|---|---|---|
| `routing_bav` | `routing ?: ?bav\b` | Technikblatt text page | yes |
| `dfw_direktversicherung` | `durchf\w{0,2}hrungsweg ?: ?direktversicherung` (OCR reads ü also as o) | Technikblatt text page | yes |
| `bav_form_direktversicherung` | `direktversicherung mit anwendung des` | title of the bAV Antrag form | yes |
| `bav_estg_100` | `(?<!\d)1[0o]{2} ?estg` (OCR drops spaces and §, reads 100 as 1oo) | bAV Antrag form | yes |
| `bav_estg_3_63` | `(?<!\d)3 ?nr\.? ?63 ?estg` | bAV Antrag form | no |
| `bav_entgeltumwandlung` | `entgeltumwandlung` | bAV forms | no |
| `finanzierung_ag` | `finanzierungsart ?: ?ag\b` | Technikblatt text page | no |

The field labels (`Routing:`, `Durchführungsweg:`) are printed on every standard Technikblatt, so a pattern always
needs the value. `§` is often read as `$` or `S` by the OCR.

### 3.5 AMD: DÄV (rule 8, AMD or AME)

DÄV = `mandantId` from the Data Matrix when it was read; otherwise one of these OCR signals:

| Signal | Pattern | Used |
|---|---|---|
| `daev_name` | `deutsche a(?:e)?rzteversicherung` | yes |
| `daev_gesellschaft` | `gesellschaft ?: ?da(?:e)?v\b` | yes |
| `daev_sender` | `absender ?:[^:]{0,150}(?:a(?:e)?rzte-?finanz\|a(?:e)?rzteversicherung\|apo-?finanz)` | yes |
| `daev_vertrieb` | `deutsche a(?:e)?rzte ?finanz\|a(?:e)?rzte-finanz\|apo ?-?finanz\|a(?:e)?rzteversicherung\.de` | no |

`daev_sender` looks only at the email sender (`[^:]` stops at `Empfaenger:`). "DBV" does not match any DÄV pattern.

### 3.6 Measured only

| Signal | Pattern | SST |
|---|---|---|
| `quoted_chain` | `\b(?:von\|from) ?:.*\b(?:gesendet\|sent) ?:` (every page) | E00 |

---

## 4. Why some signals are not in the rules

Every signal in a rule is 0 % (or close to 0 %) on the A00 stacks of the old batch.

| Signal | In its own SST | In A00 (old batch) | Reason |
|---|---|---|---|
| `daev_vertrieb` | AMD 99 % | 51–80 % | part of the list of AXA group companies printed on AXA forms |
| `any_unterstuetzungskasse` | AMU 97 %, AMB 60 % | up to 27 % | the word appears in standard form texts |
| `bav_entgeltumwandlung` | – | 0.5–1.2 % | ~600 false AMB per year in production |
| `bav_estg_3_63` | – | up to 0.6 % | also seen in E00 |
| `sup_nachbearbeitung` | A01 36 % | 0.8–6 % | also in E00 and AOR; precision ~25 % |
| `quoted_chain` | E00 12.6 % | 12–29 % | more frequent in A00 than in E00 |
| `rem_noch_mal`, `rem_erneut`, `rem_nicht_auffindbar`, `rem_wann_wird`, `rem_sachstand`, `rem_bereits_gesendet` | E00 ≤ 9 % | ≤ 1.2 % | add almost nothing to `rem_erinner` |
| `finanzierung_ag` | – | – | confirmation only |

---

## 5. Results

### New batch `antrag_life_special_SST` (12,522 stacks)

These results are from before AOR was left out; new runs score without the AOR stacks.

| SST | Stacks | Recall | Precision |
|---|---|---|---|
| AMB | 2,194 | 0.935 | 0.982 |
| E00 | 2,714 | 0.858 | 0.868 |
| AMU | 105 | 0.857 | 0.732 |
| A01 | 1,200 | 0.725 | 0.590 |
| AMD | 1,286 | 0.593 | 0.566 |
| AME | 2,486 | 0.486 | 0.584 |
| AOR | 2,479 | 0 | – |
| AMW | 47 | 0 | – |

Precision on this batch is higher than in production, because the batch has almost no A00.

### Old batch `antrag_life_A00_G07_MAD` (6,393 A00 stacks)

167 false positives (2.6 %): `e00_phrase` 63, `tb_broken_or_missing` 63 (AME 57, AMD 6), `a01_phrase` 34,
`a01_no_axa_form` 7. AMB / AMU: 0.

---

## 6. Main error sources

| # | Error | Effect | Open with |
|---|---|---|---|
| 1 | AOR has no rule | 2,479 AOR spread over A00 (1,107), AME (590), AMD (420), E00 (200), A01 (150); lowers the precision of AME, AMD and E00 | lookup in the system |
| 2 | AME / AMD with a readable Technikblatt | 777 AME and 421 AMD become A00 (~1/3 of each) | SmartFIX (`DM1` reader), Nina |
| 3 | E00 text equals A00 text | 241 E00 without reminder text become A00; 63 A00 with a reminder become E00 | Nina: is the Antrag already in the system? |
| 4 | `a01_no_axa_form` is a guess | 761 A01 found, but 271 AME, 100 AOR, 57 AMD, 45 E00 also become A01; "no AXA form" also means "AXA01 code not read" or "DBV form" | Nina: does A01 come without an Antrag form? |
| 5 | Rückdeckung | 21 AMB with `kzbAV = RUECKDECK_UK` become AMU | Nina: AMU or AMB? |
| 6 | Label noise | e.g. a reply to a Nachbearbeitung (supplementary documents) labelled E00 | Nina |