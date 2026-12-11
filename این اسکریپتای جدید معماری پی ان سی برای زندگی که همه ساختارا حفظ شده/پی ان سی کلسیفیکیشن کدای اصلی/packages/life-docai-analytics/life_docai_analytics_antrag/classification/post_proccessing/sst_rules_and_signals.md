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
| 1 | `amd_broken_daev` | AMD | Data Matrix + OCR / `mandantId` | Technikblatt `broken` before the fallback **and** DÄV (section 3.5); business rule (Maral): always AMD, no rule runs before it. Not for `no_tb`: that took A01/E00 of DÄV customers (A01 recall 0.751 → 0.677, AMD precision 0.755 → 0.662); a `no_tb` + DÄV stack becomes AMD in rule 9 |
| 2 | `amu_datamatrix` | AMU | Data Matrix | `kzbAV` contains `RUECKDECK_UK` |
| 3 | `amb_datamatrix` | AMB | Data Matrix | `kzbAV` contains `DIREKT` |
| 4 | `amu_ocr` | AMU | OCR | `kzbAV` is empty **and** a U-Kasse signal (section 3.3) |
| 5 | `amb_ocr` | AMB | OCR | `kzbAV` is empty **and** a bAV signal (section 3.4) |
| 6 | `e00_phrase` | E00 | OCR | a reminder phrase in the newest message on the email pages (section 3.1) |
| 7 | `a01_phrase` | A01 | OCR | a supplement phrase in the newest message on the email pages, or a quoted AXA Nachbearbeitung (section 3.2) |
| 8 | `a01_no_axa_form` | A01 | structure | an email page **and** no AXA form number (`forms` empty) **and** no Antrag form title in the OCR (`antrag_form_text`: `antrag ?auf ?abschluss`; for `no_tb` + DÄV stacks: AMD 153 of 162 have it, A01 19 of 114) |
| 9 | `tb_broken_or_missing` | AMD / AME | Data Matrix (+ OCR for DÄV) | Technikblatt `broken` or `no_tb` before the fallback; **AMD** if DÄV (section 3.5), else **AME** |
| – | `none` | A00 | model | no rule fired |

**Order (business, Maral / Nina):** a broken Technikblatt with DÄV is always AMD (rule 1, before everything). Then the bAV value decides, from the Data Matrix (`kzbAV`, rules 2-3) and, when it gave none, from the OCR bAV signals (rules 4-5). Of 44 stacks with `kzbAV` and 30 stacks with only OCR bAV signals where an E00/A01 phrase decided before, 71 were AMB/AMU and 3 A01 (e.g. "Der Gesellschafterbeschluss wird zeitnah nachgereicht" in a Neuantrag email). Then E00 and A01; AMU wins over AMB; AOR has the lowest priority.
**Rule 8** (`a01_no_axa_form`) is our own structural rule, not a business rule; it runs after AMB/AMU.

**Confirmed by the business (Manuela Dujimovic, 10.12.2026):**

| Case | Document class | SST | Markers on the Antrag form |
|---|---|---|---|
| bAV Direktversicherung | 40 | **AMB** (always) | "**bAV** … als **Direktversicherung** nach § 3 Nr. 63 EStG" |
| Unterstützungskasse (also a Rückdeckung for a U-Kasse) | 40 | **AMU** (always) | "Rückdeckungsversicherung … **Unterstützungskasse**" |

Orga-Nr. and the name of the VP are taken over from these forms.
So the Rückdeckung rules (`amu_datamatrix` with `RUECKDECK_UK`, `amu_ocr` with `amu_rueckdeckung_ukasse`) are right,
and the 24 stacks with a Rückdeckung for a U-Kasse labelled AMB in Snowflake are label errors (list:
`amb_rueckdeckung_ukasse.csv`; `sst_rules --label-fixes` scores them a second time with the corrected label). Open question: a private pension (Schicht 3, Routing LVB, no bAV) labelled AMB.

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
| `tb_status_before_fallback` | Technikblatt status from zxing on the normal image only (used by rules 1 and 9) |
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

**Email page** (`email_page`, listed as `MID:pdf_page` in the column `email_pages`). The selection lives in
`email_pages.py` (`email_kinds`); `sst_signals.py` uses it, and `email_pages.py` also writes it per page with the
reason (`email_page_audit.csv`). It works on the OCR lines of the page. Never an email page: a page without OCR text,
a page with an AXA form or Technikblatt code (AXA01 / AXA03, main and fallback Data Matrix cache), and a page that is
no email and starts with a form title (`antrag auf abschluss eines versicherungsvertrag`, `technikblatt`,
`gesundheitserklarung`, `gesundheitsfragen`, `sepa-lastschriftmandat`, `direktversicherung mit anwendung des`, within
the first 8 lines, checkbox marks before it skipped).

| Kind | When | Selected |
|---|---|---|
| `email` | `absender\s*:\s*.*empfa(?:e)?nger\s*:\|empfangen am\s*:` or at least 3 of `von/from:`, `gesendet/sent:`, `an/to:`, `betreff/subject:` (checked before the form title, so a body line like "Technikblatt anbei" does not hide the email) | yes |
| `letter` | `sehr geehrte` and a closing line, or `sehr geehrte` and a `Betreff:` line in the first 12 lines | yes |
| `continuation` | the next PDF page of the same MID after a selected page whose message is not closed, with evidence: consistent page numbers ("Seite 2 von 3" after "Seite 1 von 3") or the same `Betreff:` line; at most `MAX_CONTINUATION` (2, `--max-continuation`) in a row | yes |
| `continuation_candidate` | as continuation, but without evidence (e.g. a signature and an email disclaimer only) | **no** (audit only) |

Closing (per OCR line): a greeting at the start of a line, also with the name after it
(`(mit) freundliche(n) grüße(n)`, `liebe / beste / herzliche / viele grüße`, `gruß`, `freundlich grüßt`, `mfg`, `vg`,
`lg`), or "Vielen Dank" / "Herzlichen Dank" as a line of their own ("Vielen Dank für Ihre Mühe, …" inside prose is no
closing).

Why so strict: reading more pages made the rules worse. With every page after an open email read as continuation (no
evidence needed), A01 went from 0.722 / 0.830 to 0.708 / 0.810 (recall / precision): attachments such as medical
reports or the Antrag conditions ("nachträglich", "erneut", "fehlende Unterlagen") were read as the email. With the
current selection: A01 0.720 / 0.843, AME 0.570 / 0.849, E00 unchanged. The 5 A01 lost against the older selection had
been found by chance in Antrag form / conditions text that looked like a letter; their real signal is on the email
page but needs reading (e.g. "ich habe eine E-Mail von Ihnen zur Nachbearbeitung nicht finden können"): planned LLM
fallback, section 7.

**Newest message:** the phrases (3.1, 3.2) are searched only on email pages, and only in the text before the first
`\b(?:von|from) ?:`, so older emails in the chain do not count. When the text before it has no greeting and no
closing (`sehr geehrte|hallo|guten (?:tag|morgen)|\bliebe|\bgruss(?:e|en|t)?\b|\b(?:mfg|vg|lg)\b`), it is only a print
header and the newest email starts with that `Von:`: then the text up to the second `Von:` is used. When the newest
message reaches the end of the page, it runs on into the selected continuation pages, up to their first `Von:`.

`email_header` (`absender ?:.*empfa(?:e)?nger ?:`) is still counted, for rule 8.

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
| `nachbearbeitung_reply` | `antragsbearbeitung an vm\|nachbearbeitung zu einem von ihnen eingereichten`, on the **whole** email page (the AXA Nachbearbeitung is quoted) | yes |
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
| `bav_als_direktversicherung` | `\bals ?direktversicherung` | title of the newer bAV Antrag form ("bAV easyInvest als Direktversicherung"), marked by the business | no: measure first |
| `bav_estg_100` | `(?<!\d)1[0o]{2} ?estg` (OCR drops spaces and §, reads 100 as 1oo) | bAV Antrag form | yes |
| `bav_estg_3_63` | `(?<!\d)3 ?nr\.? ?63 ?estg` | anywhere (form, Merkblatt, email) | no: anywhere it made 265 E00/AME/A01 AMB |
| `bav_title_3_63` | `direktversicherung.{0,30}3 ?nr\.? ?63 ?estg` | title of the bAV Antrag form, with or without "als" ("bAV easyInvest als Direktversicherung nach § 3 Nr. 63 EStG", "Relax Rente Comfort / Direktversicherung nach § 3 Nr. 63 EStG", "Direktversicherung mit Anwendung des § 3 Nr. 63 EStG"); product name left out, the same product is also a Rückdeckung (AMU). New batch: AMB 2006, AMU 27, A01 8, AME 8, AMD 5, E00 4 stacks | yes |
| `bav_entgeltumwandlung` | `entgeltumwandlung` | bAV forms | no |
| `finanzierung_ag` | `finanzierungsart ?: ?ag\b` | Technikblatt text page | no |

The field labels (`Routing:`, `Durchführungsweg:`) are printed on every standard Technikblatt, so a pattern always
needs the value. `§` is often read as `$` or `S` by the OCR.

### 3.5 AMD: DÄV (rules 1 and 9, AMD or AME)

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
| `sup_nachbearbeitung` | A01 36 % | 0.8–6 % | also in E00 and AOR; precision ~25 % |
| `quoted_chain` | E00 12.6 % | 12–29 % | more frequent in A00 than in E00 |
| `rem_noch_mal`, `rem_erneut`, `rem_nicht_auffindbar`, `rem_wann_wird`, `rem_sachstand`, `rem_bereits_gesendet` | E00 ≤ 9 % | ≤ 1.2 % | add almost nothing to `rem_erinner` |
| `finanzierung_ag` | – | – | confirmation only |

---

## 5. Results

### New batch `antrag_life_special_SST` (12,522 stacks, 10,035 without AOR)

Current rules, AOR left out (`sst_rules.py`, 11.12.2026):

| SST | Stacks | Recall | Precision |
|---|---|---|---|
| AMB | 2,194 | 0.948 | 0.983 |
| E00 | 2,714 | 0.867 | 0.946 |
| AMU | 105 | 0.867 | 0.722 |
| A01 | 1,200 | 0.720 | 0.843 |
| AMD | 1,286 | 0.640 | 0.753 |
| AME | 2,486 | 0.570 | 0.849 |
| AMW | 47 | 0 | – |

AMU precision and AMB recall are lower than real: 24 Rückdeckungen for a U-Kasse are labelled AMB, the business says
always AMU (`sst_rules --label-fixes label_fixes.csv` scores them a second time with the corrected label).
Precision on this batch is higher than in production, because the batch has almost no A00.

How the main changes moved the scores (recall / precision):

| Step | AMB | AMU | AMD | AME | A01 | E00 |
|---|---|---|---|---|---|---|
| Start (AOR still scored) | 0.935 / 0.982 | 0.857 / 0.732 | 0.593 / 0.566 | 0.486 / 0.584 | 0.725 / 0.590 | 0.858 / 0.868 |
| AOR left out, Data Matrix first, OCR bAV before phrases | 0.984 / 0.887 | 0.886 / 0.727 | 0.606 / 0.838 | 0.516 / 0.858 | – | – |
| § 3 Nr. 63 only in the form title, broken TB + DÄV first | 0.948 / 0.983 | 0.867 / 0.722 | 0.631 / 0.755 | 0.533 / 0.860 | 0.751 / 0.758 | 0.868 / 0.946 |
| Antrag title tolerant (`antrag ?auf ?abschluss`) | 0.948 / 0.983 | 0.867 / 0.722 | 0.640 / 0.753 | 0.566 / 0.847 | 0.722 / 0.830 | 0.868 / 0.946 |
| Email pages from `email_pages.py` (now) | 0.948 / 0.983 | 0.867 / 0.722 | 0.640 / 0.753 | 0.570 / 0.849 | 0.720 / 0.843 | 0.867 / 0.946 |

The old batch was not run again with the current rules (its SST comes from the model).

### Old batch `antrag_life_A00_G07_MAD` (6,393 A00 stacks), older rules

167 false positives (2.6 %): `e00_phrase` 63, `tb_broken_or_missing` 63 (AME 57, AMD 6), `a01_phrase` 34,
`a01_no_axa_form` 7. AMB / AMU: 0.

---

## 6. Main error sources

| # | Error | Effect | Open with |
|---|---|---|---|
| 1 | AOR has no rule | left out of the scores (2,487 stacks); in production they still get another SST | lookup in AMA |
| 2 | AME / AMD with a readable Technikblatt | most of the AMD misses (403 AMD become A00 with `mandantId = DAEV`) | SmartFIX (`DM1` reader), Nina |
| 3 | Intent of the email | E00 / A01 found on the email page (98-99 % of the missed ones have one), but the text is not understood by regex (reply to a Nachbearbeitung, "wird nachgereicht" in a Neuantrag, E00 without reminder words) | planned LLM fallback (section 7), Nina |
| 4 | `a01_no_axa_form` is a guess | about 0.76 precision; A01 can also hold an Antrag form | Nina: does A01 come without an Antrag form? |
| 5 | Label noise | 24 Rückdeckungen labelled AMB (business: AMU); a private pension (Schicht 3) labelled AMB; AME with a bAV form | Nina / Manuela |
| 6 | DÄV OCR signals outside DÄV | `daev_name` also in the AXA group company lists; AMB / AME with a broken TB get the DÄV signal | logo or sender check later |

---

## 7. Planned: LLM fallback for the intent of the email (not built yet)

To be built after the rules are final (meeting with the business). Only for the intent of the sender; the Data Matrix
and bAV / DÄV rules stay as they are.

| | |
|---|---|
| When | the stack has an email page and no Data Matrix / bAV / DÄV rule decided; today it ends with `e00_phrase`, `a01_phrase`, `a01_no_axa_form`, `tb_broken_or_missing` or `none` |
| Input | OCR text of the selected email pages only (1-3 pages, `email_pages.py`), plus one line of stack facts (Antrag form in the stack yes / no, Technikblatt broken / missing); no images |
| Output | `{"intent": "reminder \| supplement \| new_application \| other", "evidence": "<short quote>"}`; reminder → E00, supplement → A01, otherwise the next rules decide |
| Prompt | the SST definitions confirmed by the business, with the real cases seen so far (reply to a Nachbearbeitung, "wird nachgereicht" in a Neuantrag, "wie von Ihnen gewünscht", E00 without reminder words) |
| Cache | one result per stack (`llm_intent.jsonl`), like the OCR and Data Matrix caches |
| Evaluation | first about 100 stacks from `a01_e00_errors.csv` against the Snowflake label, compared with the regex rules |
| Data | the emails hold personal data: internal endpoint only (e.g. SecureGPT) |

Not planned: training the PnC model on LLM-labelled email pages. The email pages are already found, the model does not
decide the SST, LLM labels would be learnt with their errors and scored against themselves, and the rare new class
could hurt A00 / G07 / MAD.