"""Per-manual-type parsing and metadata rules (Strategy pattern).

Manuals from different sources look different: the Trane IOM is a two-column
print manual with 19/15/12 pt headings; the SOP is a single-column page printed
from a browser. A profile tells the shared parser how to read one kind of
document, and adds that document's metadata (tonnage variant, asset ids,
maintenance frequency). Adding a new manufacturer means adding one profile.
"""

import re
from abc import ABC, abstractmethod

from assistant.enums import Frequency

_SAFETY_WORDS = ("WARNING", "CAUTION", "NOTICE", "SAFETY", "DANGER")
# Identifiers technicians type exactly: relay/switch names, terminals, model numbers, acronyms.
_CODE_RE = re.compile(r"\b(?:[A-Z]{2,5}\d{1,3}[A-Z]?|[A-Z]\d{1,2}-\d{1,2}|TSC\d{3}[A-Z]{2}|R-\d{3}[A-Z]?|RTRM|RTOM|RTCI|ZTS|ZSM|ECA|LTB\d?|IDM|OAS|CMMS|LOTO|BAS)\b")


def find_codes(text: str) -> list[str]:
    return sorted(set(_CODE_RE.findall(text)))


class ManualProfile(ABC):
    """How to read one kind of manual. The parser calls these hooks; subclasses fill them in."""

    two_columns: bool = False
    column_split: float = 0.0  # x position between the columns, in PDF points

    @abstractmethod
    def body_box(self, width: float, height: float) -> tuple[float, float, float, float]:
        """The page area holding content (excludes the running header and footer band)."""

    def running_header(self, header_text: str) -> str | None:
        """The page's running header (e.g. "Maintenance"), used as a fallback section name."""
        return None

    @abstractmethod
    def heading_level(self, text: str, size: float, bold: bool) -> int | None:
        """1, 2 or 3 if this line is a heading, else None."""

    def clean_line(self, text: str) -> str | None:
        """Strip profile-specific noise from a line; None drops the line entirely."""
        return text

    def start_section(self, level: int, title: str) -> None:
        """Called on every heading, so a profile can track context (e.g. the current PM task)."""

    def observe_table(self, rows: list[list[str]]) -> None:
        """Called on every data table, so a profile can read metadata from key-value tables."""

    def block_extra(self, section_path: list[str], text: str) -> dict:
        """Extra metadata for a block (stored on the chunk and filterable in Pinecone)."""
        return {}


class TraneIomProfile(ManualProfile):
    """Trane Installation, Operation & Maintenance manuals (two columns, US letter)."""

    two_columns = True
    column_split = 306.0

    def body_box(self, width: float, height: float) -> tuple[float, float, float, float]:
        return (0, 72, width, height - 45)  # running header above 72 pt; "RT-SVX37C-EN 35" footer below

    def running_header(self, header_text: str) -> str | None:
        return header_text.strip() or None

    def heading_level(self, text: str, size: float, bold: bool) -> int | None:
        # Warning labels ("WARNING", "CAUTIONs") and titles ("Hazardous Voltage!") share the bold style.
        # Labels are ALL CAPS ("WARNING", "SAFETY WARNING"); the section "Warnings, Cautions…" is not.
        is_label = text.startswith(_SAFETY_WORDS)
        if not bold or is_label or text.rstrip().endswith("!"):
            return None
        if size >= 18.5:
            return 1  # "Maintenance", "Trouble Shooting"
        if size >= 14.5:
            return 2  # "Horizontal Discharge Conversion (6 Through 10 Ton Units)"
        if 11.8 <= size <= 12.5:
            return 3  # "Monthly Maintenance", "Coil Cleaning"
        return None

    def block_extra(self, section_path: list[str], text: str) -> dict:
        joined = " ".join(section_path).lower()
        if re.search(r"6\s+through\s+10\s+ton", joined):
            tonnage = "6-10"
        elif re.search(r"\b5\s+ton\b", joined):
            tonnage = "5"
        else:
            tonnage = "all"  # applies to every size; the unit filter keeps these
        return {"tonnage": tonnage}


class SopProfile(ManualProfile):
    """Facility SOPs printed from a browser: single column, PM tasks with key-value cards."""

    _ASSET_RE = re.compile(r"\b(AHU|CH|CT)-(\d{2})\b")
    _RANGE_RE = re.compile(r"\b(AHU|CH|CT)-(\d{2})\s+(?:THROUGH|through|to|–|-)\s+(?:\1-)?(\d{2})\b")
    _FREQUENCIES = {
        "WEEKLY": Frequency.WEEKLY, "MONTHLY": Frequency.MONTHLY, "QUARTERLY": Frequency.QUARTERLY,
        "SEMI-ANNUAL": Frequency.SEMI_ANNUAL, "ANNUAL": Frequency.ANNUAL,
    }

    def __init__(self) -> None:
        self.task: dict = {}

    def body_box(self, width: float, height: float) -> tuple[float, float, float, float]:
        return (0, 0, width, height)  # header/footer are removed by line cleaning below

    def heading_level(self, text: str, size: float, bold: bool) -> int | None:
        if re.match(r"^PM TASK \d+", text):
            return 2
        if re.match(r"^\d\.\s+[A-Z][A-Z &/-]+$", text) or text.startswith("EQUIPMENT ASSET REGISTER"):
            return 1
        if bold and size >= 13.5:
            return 1  # document title lines
        if text in {"Procedure Steps", "Safety & PPE"}:
            return 3
        return None

    def clean_line(self, text: str) -> str | None:
        # Browser-print boilerplate: "15/09/2026, 16:50 <title>" header and a "file:///…" footer path.
        if "file:///" in text:
            return None
        text = re.sub(r"^\d{2}/\d{2}/\d{4}, \d{2}:\d{2}\s*", "", text)
        text = text.replace("SOP-HVAC-001 — Chiller Plant and Air Handling Unit Preventive Maintenance", "").strip()
        return text or None

    def expand_assets(self, text: str) -> list[str]:
        ids = {f"{p}-{n}" for p, n in self._ASSET_RE.findall(text)}
        for prefix, start, end in self._RANGE_RE.findall(text):
            ids |= {f"{prefix}-{i:02d}" for i in range(int(start), int(end) + 1)}
        return sorted(ids)

    def start_section(self, level: int, title: str) -> None:
        if level == 1:
            self.task = {}
        elif level == 2:  # "PM TASK 2 — MONTHLY: AHU-01 THROUGH AHU-08 FILTER …"
            number = re.match(r"PM TASK (\d+)", title)
            freq = next((f for word, f in self._FREQUENCIES.items() if f"— {word}" in title.upper()), None)
            self.task = {"pm_task": int(number.group(1)) if number else None, "asset_ids": self.expand_assets(title)}
            if freq:
                self.task["frequency"] = freq

    def observe_table(self, rows: list[list[str]]) -> None:
        for row in rows:
            cells = [c for c in row if c]
            if len(cells) >= 2 and self.task:
                key, value = cells[0].strip().lower(), cells[1].strip()
                if key == "asset":
                    self.task["asset_ids"] = sorted(set(self.task.get("asset_ids", [])) | set(self.expand_assets(value)))
                elif key == "est. duration":
                    self.task["est_duration"] = value

    def block_extra(self, section_path: list[str], text: str) -> dict:
        if self.task:
            return {k: v for k, v in self.task.items() if v not in (None, [])}
        # Sections outside a PM task (purpose, safety, records) apply to every asset.
        # The asset register itself names every asset, so it matches any asset filter.
        assets = self.expand_assets(text)
        return {"asset_ids": assets + ["ALL"] if assets else ["ALL"]}


PROFILES: dict[str, type[ManualProfile]] = {"trane_iom": TraneIomProfile, "sop": SopProfile}
