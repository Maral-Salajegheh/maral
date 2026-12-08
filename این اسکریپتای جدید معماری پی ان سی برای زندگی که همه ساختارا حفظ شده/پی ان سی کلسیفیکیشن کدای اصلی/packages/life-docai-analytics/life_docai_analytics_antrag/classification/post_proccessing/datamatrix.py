"""Data Matrix core: read the codes of a page, cache them per image_path, join the AXA03 chunks of a group of pages
and decode them (Python port of tbDmToStringByHeader / tbCheckDocClassForContainer, AXATechnikblatt.spl).

A stack can hold several Technikblätter: they are split by consecutive PDF pages and checked one by one.

Used by datamatrix_signals.py (per stack, pipeline) and tb_datamatrix_check.py (per document, validation).
"""

import base64
import gzip
import json
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import zxingcpp
from PIL import Image, ImageFilter, ImageOps
from tqdm import tqdm

HEADER = "AXA03"
PARTNER, ZUSATZ, ANTRAG, ANGEBOT = "0000000100", "0000000101", "0000000102", "0000000103"
REQUIRED = {ANTRAG, ANGEBOT}
KNOWN = {PARTNER, ZUSATZ, ANTRAG, ANGEBOT}
TB_FORMS = {"D21011325", "D21011326", "D21012001"}
FORM_PATTERN = re.compile(r"^AXA01(D\d{8})")
# Contract fields read from the decoded XML: tag name -> container (0000000103 Angebot, 0000000102 Antrag).
FIELDS = {"kzbAV": "0000000103", "c_schicht": "0000000103", "kzFinanz": "0000000103", "mandantId": "0000000103",
          "c_gesellschaft": "0000000103", "pdId": "0000000103", "companyId": "0000000102"}


# ---------------------------------------------------------------------------
# Reading one page
# ---------------------------------------------------------------------------

def load_gray(path):
    with Image.open(path) as image:
        return image.convert("L")


def zxing_texts(image):
    return [code.text for code in zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.DataMatrix)]


def fallback_texts(image):
    """zxing on a contrast-stretched, a sharpened and a 2x upscaled copy of the page."""
    variants = (ImageOps.autocontrast(image, cutoff=1),
                image.filter(ImageFilter.UnsharpMask(radius=2, percent=200, threshold=0)),
                image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS))
    return [text for variant in variants for text in zxing_texts(variant)]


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
# Decoding a group of pages (a document or a stack)
# ---------------------------------------------------------------------------

def read_chunks(page_texts):
    """AXA03 chunks {container: {number: base64}}, chunk totals, the other Data Matrix texts and containers with conflicting chunks."""
    chunks, totals, other, conflicts = {}, {}, [], set()
    for text in (text for texts in page_texts for text in texts):
        container, number, total, value = text[5:15], text[15:18], text[18:21], text[21:]
        if not text.startswith(HEADER) or not total.isdigit():
            other.append(text[:80])  # e.g. the small page-id Data Matrix
            continue
        if chunks.get(container, {}).get(number, value) != value:
            conflicts.add(container)  # same chunk number with another text, e.g. two Technikblätter in one document
        chunks.setdefault(container, {})[number] = value
        totals[container] = int(total)
    return chunks, totals, other, conflicts


def complete_containers(chunks, totals):
    return {c for c in chunks if len(chunks[c]) == totals[c]}


def payload(chunks, container):
    joined = "".join(chunks[container][n] for n in sorted(chunks[container]))
    try:
        return gzip.decompress(base64.b64decode(joined))
    except (ValueError, OSError, zlib.error):
        return None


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


def tb_status(chunks, complete, conflicts, undecodable, forms):
    """no_tb, broken, intact; unknown when two Technikblätter are mixed or a payload does not open."""
    if conflicts or undecodable:
        return "unknown"
    if not chunks and not set(forms) & TB_FORMS:
        return "no_tb"
    return "intact" if REQUIRED <= complete else "broken"


# ---------------------------------------------------------------------------
# Several Technikblätter in one stack
# ---------------------------------------------------------------------------

def technikblatt_groups(locations, page_texts):
    """Page texts per Technikblatt: the AXA03 pages, split where the MID changes or the PDF pages are not consecutive.

    locations: (MID, pdf page number) per page, in the same order as page_texts.
    """
    groups, previous = [], None
    for (mid, page), texts in sorted(zip(locations, page_texts), key=lambda item: item[0]):
        if not any(text.startswith(HEADER) for text in texts):
            continue
        if previous != (mid, page - 1):
            groups.append([])
        groups[-1].append(texts)
        previous = (mid, page)
    return groups


def group_status(page_texts):
    """Status and payloads of one Technikblatt."""
    chunks, _, complete, conflicts, payloads = decode_texts(page_texts)
    undecodable = [c for c, data in payloads.items() if data is None]
    return tb_status(chunks, complete, conflicts, undecodable, []), payloads


def stack_status(statuses, forms):
    """broken if one Technikblatt is broken, intact if all are intact; without AXA03 chunks no_tb or broken as before."""
    if not statuses:
        return tb_status({}, set(), set(), [], forms)
    if "broken" in statuses:
        return "broken"
    return "intact" if set(statuses) == {"intact"} else "unknown"


def technikblaetter(locations, page_texts):
    """Stack status, number of Technikblätter and the payloads of the intact ones."""
    results = [group_status(texts) for texts in technikblatt_groups(locations, page_texts)]
    statuses = [status for status, _ in results]
    intact = [payloads for status, payloads in results if status == "intact"]
    return stack_status(statuses, form_numbers(page_texts)), len(results), intact


def contract_fields(payload_list):
    """Values of FIELDS in the decoded XML of the intact Technikblätter; several values are joined with |."""
    row = {}
    for name, container in FIELDS.items():
        texts = [(payloads.get(container) or b"").decode("utf-8", errors="replace") for payloads in payload_list]
        values = [value for text in texts for value in re.findall(rf"<(?:\w+:)?{name}>([^<]*)</", text)]
        row[name] = "|".join(dict.fromkeys(values))
    return row
