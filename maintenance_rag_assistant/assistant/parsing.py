"""PDF parsing: the first place RAG goes wrong (problems P1, P2 and P3).

Two parsers, so the demo can compare them:
- `PlainParser` is what most tutorials do: `page.extract_text()`. On a two-column
  page it reads straight across both columns and interleaves the sentences.
- `LayoutParser` reads each column separately, pulls tables out as tables
  (WARNING boxes become warning blocks), removes repeated headers/footers,
  and tracks the heading hierarchy so every block knows its section.
"""

import collections
import logging
import re
from pathlib import Path

import pdfplumber

from assistant.enums import ChunkType, SafetyLevel
from assistant.models import Block
from assistant.profiles import ManualProfile

log = logging.getLogger(__name__)

_LIST_RE = re.compile(r"^(\d{1,2}\.|[a-h]\.|•|–)\s")
_CAPTION_RE = re.compile(r"^(Table \d+)\.")


class PlainParser:
    """The naive baseline: one blob of text per page, no structure."""

    def parse(self, path: Path) -> list[tuple[int, str]]:
        with pdfplumber.open(path) as pdf:
            return [(i, page.extract_text() or "") for i, page in enumerate(pdf.pages, 1)]


class LayoutParser:
    """Layout-aware parsing driven by a ManualProfile (Strategy)."""

    def __init__(self, profile: ManualProfile) -> None:
        self.profile = profile
        self.stats: dict[str, int] = collections.Counter()

    # ------------------------------------------------------------ public

    def parse(self, path: Path) -> list[Block]:
        with pdfplumber.open(path) as pdf:
            pages = [self._page_items(page) for page in pdf.pages]
        boilerplate = self._repeated_lines(pages)
        blocks: list[Block] = []
        section: list[str] = []
        for page_no, (header, items) in enumerate(pages, 1):
            blocks.extend(self._blocks_for_page(page_no, header, items, boilerplate, section))
        self.stats["blocks"] = len(blocks)
        self.stats["pages"] = len(pages)
        log.info("Parsed %s: %s", path.name, dict(self.stats))
        return blocks

    # ------------------------------------------------------------ per page: lines and tables in reading order

    def _page_items(self, page) -> tuple[str | None, list[dict]]:
        x0, top, x1, bottom = self.profile.body_box(page.width, page.height)
        header_words = [w["text"] for w in page.extract_words() if w["bottom"] <= top]
        header = self.profile.running_header(" ".join(header_words)) if header_words else None
        body = page.crop((x0, top, x1, bottom))

        tables = body.find_tables()
        # Ruled tables often leave their first/last columns unruled (Trane Table 6: "Test Step"
        # and "Ohms"). Pull words aligned with each row back into the table.
        widened = [self._widen_rows(body, t, x0, x1) for t in tables]
        widened += self._rule_only_tables(body, [box for _, box in widened], x0, top, x1, bottom)
        widened = [(rows, box) for rows, box in widened if not any(o is not box and _inside(box, o) for _, o in widened)]
        boxes = [box for _, box in widened]

        def outside_tables(obj) -> bool:
            cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
            return not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)

        text_only = body.filter(outside_tables)
        columns = self._columns(text_only, x0, top, x1, bottom)
        items: list[dict] = []

        # Big headings can run across both columns; read those full-width first, so the
        # column split doesn't cut "Warnings, Cautions and Notices" into two pieces.
        spanning: list[tuple] = []
        if len(columns) == 2:
            split = self.profile.column_split
            for ln in text_only.extract_text_lines(return_chars=True, strip=True):
                # A real spanning heading is large throughout AND has glyphs in the column gutter;
                # otherwise it's two separate column lines that happen to share a baseline.
                big = min(c["size"] for c in ln["chars"]) >= 14.5
                crosses = ln["x0"] < split - 12 and ln["x1"] > split + 12
                in_gutter = crosses and any(split - 12 <= c["x0"] <= split + 12 for c in ln["chars"])
                if big and in_gutter:
                    items.append(self._line_item(ln, col=-1))
                    spanning.append((ln["top"] - 1, ln["bottom"] + 1))
            if spanning:
                text_only = text_only.filter(lambda o: not any(a <= (o["top"] + o["bottom"]) / 2 <= b for a, b in spanning))

        for col, box in enumerate(columns):
            items.extend(self._line_item(ln, col) for ln in text_only.crop(box).extract_text_lines(return_chars=True, strip=True))
        for rows, box in widened:
            col = 1 if len(columns) == 2 and box[0] >= self.profile.column_split - 5 else 0
            items.append({"kind": "table", "col": col, "top": box[1], "rows": rows})
        items.sort(key=lambda it: (it["col"], it["top"]))  # left column top→bottom, then right column
        return header, items

    @staticmethod
    def _widen_rows(page, table, x_min: float, x_max: float) -> tuple[list[list[str | None]], tuple]:
        """Extend each table row with unruled words to its left/right that share the row's band."""
        rows = table.extract()
        tx0, ttop, tx1, tbottom = table.bbox
        # Only real grids (3+ columns) get widened; 1-2 column boxes are warnings/callouts whose
        # neighbours are ordinary prose from the other column.
        if not rows or len(rows[0]) < 3:
            return rows, table.bbox
        words = [w for w in page.extract_words() if ttop <= (w["top"] + w["bottom"]) / 2 <= tbottom]
        side = [w for w in words if (w["x1"] <= tx0 and tx0 - w["x0"] < 90) or (w["x0"] >= tx1 and w["x1"] - tx1 < 60)]
        if not side or len(table.rows) != len(rows):
            return rows, table.bbox
        widened = []
        for row, cells in zip(table.rows, rows):
            _, rtop, _, rbottom = row.bbox
            in_band = [w for w in side if rtop - 1 <= (w["top"] + w["bottom"]) / 2 <= rbottom + 1]
            left = " ".join(w["text"] for w in in_band if w["x1"] <= tx0) or None
            right = " ".join(w["text"] for w in in_band if w["x0"] >= tx1) or None
            widened.append([left, *cells, right])
        # Drop side columns that ended up empty everywhere.
        keep = [i for i in range(len(widened[0])) if any(r[i] for r in widened)]
        new_x0 = min([tx0] + [w["x0"] for w in side])
        new_x1 = max([tx1] + [w["x1"] for w in side])
        return [[r[i] for i in keep] for r in widened], (max(x_min, new_x0), ttop, min(x_max, new_x1), tbottom)

    def _rule_only_tables(self, body, boxes, x0, top, x1, bottom) -> list[tuple[list[list[str]], tuple]]:
        """Captioned tables with row rules but no column rules (Trane Table 7), which find_tables misses.

        Rows are the bands between the horizontal rules under the caption (stopping at the first big
        gap); columns are rebuilt from the data values, with "3 1/2" and "3.8 - 4.8" kept whole.
        """
        split = self.profile.column_split
        ranges = [(x0, split), (split, x1)] if self.profile.two_columns else [(x0, x1)]
        found = []
        for cx0, cx1 in ranges:
            for cap in body.crop((cx0, top, cx1, bottom)).extract_text_lines():
                if not _CAPTION_RE.match(cap["text"]):
                    continue
                if any(cap["top"] - 5 <= b[1] <= cap["bottom"] + 40 and b[0] - 5 <= cap["x0"] <= b[2] for b in boxes):
                    continue  # a ruled table already follows this caption
                rules = [ln for ln in body.horizontal_edges if ln["top"] > cap["bottom"] and ln["x0"] >= cx0 - 5 and ln["x1"] <= cx1 + 5 and ln["x1"] - ln["x0"] > 80]
                ys: list[float] = []
                for y in sorted({round(ln["top"], 1) for ln in rules}):
                    gap = y - (ys[-1] if ys else cap["bottom"])
                    if gap > (40 if not ys else 70):  # the header band can be ~60pt tall
                        break
                    if not ys or gap > 2:
                        ys.append(y)
                if len(ys) < 4:
                    continue
                tx0, tx1 = min(ln["x0"] for ln in rules), max(ln["x1"] for ln in rules)
                bands = [body.crop((tx0, a, tx1, b)).extract_words() for a, b in zip(ys, ys[1:])]
                while bands and not any(c.isdigit() for w in bands[-1] for c in w["text"]):
                    bands.pop()  # the rules of the next box (a WARNING) are not table rows
                grid = _grid_from_words(bands)
                if grid and len(grid[0]) >= 3:
                    found.append((grid, (tx0, ys[0], tx1, ys[-1])))
        return found

    @staticmethod
    def _line_item(ln: dict, col: int) -> dict:
        chars = ln["chars"]
        return {
            "kind": "line", "col": col, "top": ln["top"], "bottom": ln["bottom"],
            "text": ln["text"].replace("\uf020", "").strip(),  # private-use glyph the Trane PDF scatters around
            "size": round(max(c["size"] for c in chars), 1),
            "bold": any(w in chars[0]["fontname"] for w in ("Bold", "Black")),
        }

    def _columns(self, page, x0, top, x1, bottom) -> list[tuple]:
        """Two column boxes when the right half really holds text, else one full-width box."""
        split = self.profile.column_split
        if self.profile.two_columns and sum(w["x0"] >= split - 5 for w in page.extract_words()) >= 15:
            self.stats["two_column_pages"] += 1
            return [(x0, top, split, bottom), (split, top, x1, bottom)]
        return [(x0, top, x1, bottom)]

    # ------------------------------------------------------------ boilerplate (P2)

    def _repeated_lines(self, pages) -> set[str]:
        """Lines that appear (digits ignored) on at least half the pages are headers/footers."""
        counts = collections.Counter()
        for _, items in pages:
            counts.update({_normalise(it["text"]) for it in items if it["kind"] == "line"})
        threshold = max(3, len(pages) // 2)
        return {line for line, n in counts.items() if n >= threshold and len(line) < 140}

    # ------------------------------------------------------------ grouping lines into blocks

    def _blocks_for_page(self, page_no, header, items, boilerplate, section) -> list[Block]:
        blocks: list[Block] = []
        current: dict | None = None
        caption: str | None = None
        last_heading_level: int | None = None

        def flush() -> None:
            nonlocal current
            if current and current["text"].strip():
                path = section[:] or ([header] if header else [])
                blocks.append(Block(
                    type=ChunkType.TEXT, text=current["text"].strip(), page=page_no, section_path=path,
                    is_list_item=current["list"], extra=self.profile.block_extra(path, current["text"]),
                ))
            current = None

        for it in items:
            if it["kind"] == "table":
                flush()
                last_heading_level = None
                block = self._table_block(it["rows"], page_no, section[:] or ([header] if header else []), caption)
                if block:
                    blocks.append(block)
                caption = None
                continue

            if _normalise(it["text"]) in boilerplate:
                self.stats["boilerplate_lines_removed"] += 1
                continue
            text = self.profile.clean_line(it["text"])
            if text is None:
                self.stats["boilerplate_lines_removed"] += 1
                continue
            if text != it["text"]:
                self.stats["boilerplate_lines_trimmed"] += 1

            # A running header that slipped into the body ("Installation" at the top of a column).
            if it["size"] < 12 and it["bold"] and text in {header, *(section[:1])} and len(text.split()) <= 4:
                self.stats["boilerplate_lines_removed"] += 1
                continue

            level = self.profile.heading_level(text, it["size"], it["bold"])
            if level:
                flush()
                if level == last_heading_level and len(section) >= level:  # a heading wrapped onto two lines
                    section[level - 1] = f"{section[level - 1]} {text}"
                else:
                    del section[level - 1:]
                    section.extend([""] * (level - 1 - len(section)))
                    section.append(text)
                self.profile.start_section(level, section[level - 1])
                last_heading_level = level
                self.stats["headings"] += 1
                continue
            last_heading_level = None

            if _CAPTION_RE.match(text):
                caption = text  # attaches to the next table on this page
                continue

            if _LIST_RE.match(text):
                flush()
                current = {"text": text, "list": True, "col": it["col"], "bottom": it["bottom"]}
            elif current and current["col"] == it["col"] and it["top"] - current["bottom"] < 8:
                current["text"] += " " + text
                current["bottom"] = it["bottom"]
            else:
                flush()
                current = {"text": text, "list": False, "col": it["col"], "bottom": it["bottom"]}
        flush()
        for b in blocks:  # empty placeholders from skipped heading levels
            b.section_path = [s for s in b.section_path if s]
        return blocks

    def _table_block(self, rows, page_no, path, caption) -> Block | None:
        rows = [[(c or "").replace("\n", " ").replace("\uf020", "").strip() for c in r] for r in rows if any(r)]
        if not rows:
            return None
        first = rows[0][0].upper()
        level = next((lvl for lvl in SafetyLevel if first.startswith(lvl.value)), None)
        if level:  # a boxed WARNING / CAUTION / NOTICE (P5 needs these as their own blocks)
            self.stats["warnings"] += 1
            text = " ".join(c for r in rows for c in r if c)
            return Block(type=ChunkType.WARNING, text=text, page=page_no, section_path=path,
                         safety_level=level, extra=self.profile.block_extra(path, text))
        self.profile.observe_table(rows)
        self.stats["tables"] += 1
        header, *body = rows
        md = ["| " + " | ".join(h or " " for h in header) + " |", "|" + "---|" * len(header)]
        md += ["| " + " | ".join(c or " " for c in r) + " |" for r in body]
        text = (f"{caption}\n" if caption else "") + "\n".join(md)
        return Block(type=ChunkType.TABLE, text=text, page=page_no, section_path=path, caption=caption,
                     extra=self.profile.block_extra(path, text))


def _inside(a: tuple, b: tuple) -> bool:
    """Box a lies within box b (a sub-grid pdfplumber found inside a bigger table)."""
    return b[0] - 2 <= a[0] and b[1] - 2 <= a[1] and a[2] <= b[2] + 2 and a[3] <= b[3] + 2


_FRACTION_RE = re.compile(r"^\d+/\d+$")


def _merge_values(words: list[dict]) -> list[dict]:
    """Join words that form one value: "3 1/2", "3.8 - 4.8", or glyphs closer than 3.5pt."""
    merged: list[dict] = []
    for w in sorted(words, key=lambda w: w["x0"]):
        prev = merged[-1] if merged else None
        joins = prev and (
            w["x0"] - prev["x1"] < 3.5
            or (_FRACTION_RE.match(w["text"]) and prev["text"].isdigit() and w["x0"] - prev["x1"] < 8)
            or w["text"] == "-" or prev["text"].endswith("-")
        )
        if joins:
            prev.update(text=f"{prev['text']} {w['text']}", x1=w["x1"])
        else:
            merged.append({"text": w["text"], "x0": w["x0"], "x1": w["x1"], "top": w["top"]})
    return merged


def _grid_from_words(bands: list[list[dict]]) -> list[list[str]]:
    """Rows of cells: column centres are clustered from the data rows (all but the first band)."""
    centres = sorted((v["x0"] + v["x1"]) / 2 for band in bands[1:] for v in _merge_values(band))
    groups: list[list[float]] = []
    for c in centres:
        if groups and c - groups[-1][-1] <= 8:
            groups[-1].append(c)
        else:
            groups.append([c])
    middles = [sum(g) / len(g) for g in groups]
    cuts = [(a + b) / 2 for a, b in zip(middles, middles[1:])]
    rows = []
    for i, band in enumerate(bands):
        cells: list[list[dict]] = [[] for _ in middles]
        for v in band if i == 0 else _merge_values(band):  # header words land under their column
            cells[sum((v["x0"] + v["x1"]) / 2 > c for c in cuts)].append(v)
        rows.append([" ".join(w["text"] for w in sorted(c, key=lambda w: (round(w["top"]), w["x0"]))) for c in cells])
    return rows


def _normalise(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())
