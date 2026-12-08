"""Pure-stdlib rich HTML parser for Track B (article-embedded semantic sets).

Extracts structured tables and bullet/numbered lists from Wikipedia HTML while
preserving signals that plain Markdown destroys:
- rowspan / colspan grid expansion
- cell hyperlinks (internal wiki links vs external links)
- visual winner/emphasis cues: [BOLD], [HIGHLIGHT] (yellow/green/gold CSS or table-yes/won), symbols (‡, †, ★)
- section hierarchy and footnote markers
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from typing import Any


SKIP_SECTIONS = {
    "references",
    "see also",
    "external links",
    "notes",
    "further reading",
    "bibliography",
    "footnotes",
    "sources",
    "lists",
    "gallery",
    "参考文献",
    "参考资料",
    "外部链接",
    "外部連結",
    "参见",
    "參見",
    "注释",
    "注釋",
    "备注",
    "備註",
    "延伸阅读",
    "相關條目",
}

SKIP_TABLE_CLASSES = {
    "infobox",
    "navbox",
    "navbox-inner",
    "navbox-subgroup",
    "ambox",
    "tmbox",
    "ombox",
    "cmbox",
    "imbox",
    "fmbox",
    "sidebar",
    "metadata",
    "vertical-navbox",
    "mbox-small",
    "toccolours",
}

HIGHLIGHT_CLASSES = {"table-yes", "yes", "won", "table-yes2"}
WINNER_BG_RE = re.compile(
    r"background(?:-color)?\s*:\s*(?:#(?:faeb86|ffebad|ffd700|ffff99|ffe680|99ff99|90ff90|dfd|ddffdd|ccffcc|cfe2f3|b0e0e6|f9e79f|f7dc6f|fcf3cf|d4efdf|a9dfbf|ffdf80|ffec8b|fff2cc|d9ead3)|yellow|gold|lightgreen|palegreen|khaki|wheat)",
    re.IGNORECASE,
)
WINNER_SYMBOL_RE = re.compile(r"[‡†★☆🏆]")
WS_RE = re.compile(r"\s+")
# Alphabetical pagination headings like "A", "N", "Le", "A–C", "Fo–Fu", "0–9"
ALPHA_SLICE_SECTION_RE = re.compile(
    r"^(?:[A-Z][a-z]{0,2}|[0-9])(?:\s*[–\-–—]\s*(?:[A-Z][a-z]{0,2}|[0-9]))?$"
)


@dataclass(slots=True)
class CellLink:
    text: str
    url: str
    is_wiki: bool = False
    is_redlink: bool = False


@dataclass(slots=True)
class RichCell:
    text: str
    is_header: bool = False
    is_bold: bool = False
    is_highlighted: bool = False
    has_winner_symbol: bool = False
    links: list[CellLink] = field(default_factory=list)
    rowspan: int = 1
    colspan: int = 1

    def annotated_text(self) -> str:
        tags: list[str] = []
        if self.is_highlighted:
            tags.append("[HIGHLIGHT]")
        if self.is_bold:
            tags.append("[BOLD]")
        if self.has_winner_symbol:
            tags.append("[MARK]")
        prefix = "".join(tags)
        return f"{prefix} {self.text}".strip() if prefix else self.text


@dataclass(slots=True)
class ExtractedBlock:
    block_id: str
    block_type: str  # "table" | "list"
    section: str
    headers: list[str]
    rows: list[list[RichCell]]
    page_title: str = ""
    page_url: str = ""

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def link_density(self) -> float:
        if not self.rows:
            return 0.0
        rows_with_link = sum(
            1 for row in self.rows if any(cell.links for cell in row)
        )
        return rows_with_link / len(self.rows)

    @property
    def highlight_row_count(self) -> int:
        return sum(
            1
            for row in self.rows
            if any(c.is_highlighted or c.has_winner_symbol for c in row)
        )

    @property
    def bold_row_count(self) -> int:
        return sum(1 for row in self.rows if any(c.is_bold for c in row))

    def to_preview_text(self, *, head: int = 5, tail: int = 2) -> str:
        lines = [
            f"[{self.block_id}] type={self.block_type} section={self.section!r} "
            f"rows={self.row_count} link_density={self.link_density:.2f} "
            f"highlighted_rows={self.highlight_row_count} bold_rows={self.bold_row_count}"
        ]
        if self.headers:
            lines.append("Headers: " + " | ".join(self.headers))
        indices = list(range(min(head, len(self.rows))))
        if len(self.rows) > head + tail:
            tail_indices = list(range(len(self.rows) - tail, len(self.rows)))
        else:
            tail_indices = list(range(len(indices), len(self.rows)))
        for idx in indices:
            row_str = " | ".join(c.annotated_text()[:80] for c in self.rows[idx])
            lines.append(f"  [R{idx}] {row_str}")
        if len(self.rows) > head + tail:
            lines.append(f"  ... ({len(self.rows) - head - tail} rows omitted) ...")
        for idx in tail_indices:
            row_str = " | ".join(c.annotated_text()[:80] for c in self.rows[idx])
            lines.append(f"  [R{idx}] {row_str}")
        return "\n".join(lines)

    def to_full_rows_text(self, *, max_rows: int = 120) -> str:
        lines = [f"[{self.block_id}] section={self.section!r}"]
        if self.headers:
            lines.append("Headers: " + " | ".join(self.headers))
        for idx, row in enumerate(self.rows[:max_rows]):
            parts = []
            for cell in row:
                txt = cell.annotated_text()
                wiki_links = [lnk.url for lnk in cell.links if lnk.is_wiki and not lnk.is_redlink]
                if wiki_links:
                    parts.append(f"{txt} ({wiki_links[0]})")
                else:
                    parts.append(txt)
            lines.append(f"[R{idx}] " + " | ".join(parts))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "block_type": self.block_type,
            "section": self.section,
            "headers": self.headers,
            "row_count": self.row_count,
            "link_density": round(self.link_density, 3),
            "highlight_row_count": self.highlight_row_count,
            "bold_row_count": self.bold_row_count,
            "rows": [
                [
                    {
                        "text": c.text,
                        "is_header": c.is_header,
                        "is_bold": c.is_bold,
                        "is_highlighted": c.is_highlighted,
                        "has_winner_symbol": c.has_winner_symbol,
                        "links": [asdict(lnk) for lnk in c.links],
                    }
                    for c in row
                ]
                for row in self.rows
            ],
        }


def _clean_text(text: str) -> str:
    return WS_RE.sub(" ", text).strip()


def _parse_span(value: str | None) -> int:
    if not value:
        return 1
    m = re.match(r"(\d+)", value.strip())
    if not m:
        return 1
    return max(1, min(int(m.group(1)), 50))


def _is_highlighted_attrs(classes: set[str], style: str) -> bool:
    if classes & HIGHLIGHT_CLASSES:
        return True
    if style and WINNER_BG_RE.search(style):
        return True
    return False


def _expand_table_grid(raw_rows: list[list[RichCell]]) -> tuple[list[str], list[list[RichCell]]]:
    """Resolve rowspan & colspan into a uniform 2D grid and split header vs data rows."""
    grid: list[list[RichCell]] = []
    pending: dict[tuple[int, int], RichCell] = {}

    for r_idx, raw_row in enumerate(raw_rows):
        row_cells: list[RichCell] = []
        col_idx = 0
        for cell in raw_row:
            while (r_idx, col_idx) in pending:
                row_cells.append(pending.pop((r_idx, col_idx)))
                col_idx += 1
            for dr in range(cell.rowspan):
                for dc in range(cell.colspan):
                    clone = RichCell(
                        text=cell.text,
                        is_header=cell.is_header,
                        is_bold=cell.is_bold,
                        is_highlighted=cell.is_highlighted,
                        has_winner_symbol=cell.has_winner_symbol,
                        links=list(cell.links),
                        rowspan=1,
                        colspan=1,
                    )
                    if dr == 0:
                        row_cells.append(clone)
                    else:
                        pending[(r_idx + dr, col_idx + dc)] = clone
            col_idx += cell.colspan
        while (r_idx, col_idx) in pending:
            row_cells.append(pending.pop((r_idx, col_idx)))
            col_idx += 1
        if row_cells and any(c.text for c in row_cells):
            grid.append(row_cells)

    if not grid:
        return [], []

    header_rows: list[list[RichCell]] = []
    data_start = 0
    for idx, row in enumerate(grid[:3]):
        header_ratio = sum(1 for c in row if c.is_header) / max(1, len(row))
        if header_ratio >= 0.7:
            header_rows.append(row)
            data_start = idx + 1
        else:
            break

    max_cols = max(len(r) for r in grid)
    headers: list[str] = []
    if header_rows:
        for c_idx in range(max_cols):
            parts: list[str] = []
            for hrow in header_rows:
                if c_idx < len(hrow):
                    txt = hrow[c_idx].text
                    if txt and (not parts or parts[-1] != txt):
                        parts.append(txt)
            headers.append(" / ".join(parts) if parts else f"Col{c_idx + 1}")
    else:
        headers = [f"Col{c_idx + 1}" for c_idx in range(max_cols)]

    # Filter out repeated mid-table subheader rows (e.g., interleaved award-category <th> rows)
    data_rows: list[list[RichCell]] = []
    for row in grid[data_start:]:
        header_ratio = sum(1 for c in row if c.is_header) / max(1, len(row))
        if header_ratio >= 0.7:
            continue
        data_rows.append(row)
    return headers, data_rows


class _RichWikiHTMLParser(HTMLParser):
    """Streaming HTML parser that extracts rich wikitable and list blocks."""

    def __init__(self, *, lang: str = "en") -> None:
        super().__init__(convert_charrefs=True)
        self.wiki_origin = f"https://{lang}.wikipedia.org"
        self.blocks: list[ExtractedBlock] = []
        self._table_counter = 0
        self._list_counter = 0

        self._current_section = "Lead"
        self._in_heading = False
        self._heading_buf: list[str] = []

        self._skip_depth = 0
        self._in_style_or_script = 0

        # Table state (track top-level eligible tables; skip nested subtables cleanly)
        self._table_depth = 0
        self._active_table_depth: int | None = None
        self._active_table_rows: list[list[RichCell]] = []
        self._current_row: list[RichCell] | None = None
        self._current_row_highlighted = False
        self._current_cell: RichCell | None = None
        self._cell_text_buf: list[str] = []
        self._bold_depth = 0

        # List state (only outside tables)
        self._list_depth = 0
        self._active_list_items: list[RichCell] = []
        self._current_li: RichCell | None = None
        self._li_text_buf: list[str] = []

        # Link state
        self._active_link_href: str | None = None
        self._active_link_red = False
        self._active_link_buf: list[str] = []

    def _in_skipped_section(self) -> bool:
        sec = self._current_section.strip()
        if sec.lower() in SKIP_SECTIONS:
            return True
        if ALPHA_SLICE_SECTION_RE.match(sec):
            return True
        return False

    def _resolve_href(self, href: str) -> tuple[str, bool]:
        if href.startswith("/wiki/"):
            return urllib.parse.urljoin(self.wiki_origin, href), True
        if href.startswith("//"):
            return "https:" + href, False
        if href.startswith("http://") or href.startswith("https://"):
            is_wiki = "wikipedia.org/wiki/" in href
            return href, is_wiki
        return urllib.parse.urljoin(self.wiki_origin, href), False

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs = dict(attrs_list)
        classes = set((attrs.get("class") or "").split())
        style = attrs.get("style") or ""

        if tag in ("style", "script"):
            self._in_style_or_script += 1
            return
        if self._in_style_or_script > 0:
            return

        # Skip navboxes, toc, reflist, citation popups
        if self._skip_depth > 0:
            self._skip_depth += 1
            return
        if classes & {"navbox", "reflist", "references", "toc", "mw-editsection", "hatnote", "mbox-small"}:
            self._skip_depth = 1
            return

        if tag in ("h2", "h3", "h4") and self._table_depth == 0:
            self._in_heading = True
            self._heading_buf = []
            return

        if tag in ("b", "strong"):
            self._bold_depth += 1
            return

        if tag == "a" and (self._current_cell is not None or self._current_li is not None):
            href = attrs.get("href") or ""
            if href and not href.startswith("#"):
                self._active_link_href = href
                self._active_link_red = "new" in classes or "redlink=1" in href
                self._active_link_buf = []
            return

        if tag == "table":
            self._table_depth += 1
            if self._active_table_depth is None and not self._in_skipped_section():
                is_data_table = bool(classes & {"wikitable", "sortable", "plainrowheaders"})
                is_skipped = bool(classes & SKIP_TABLE_CLASSES)
                if is_data_table and not is_skipped:
                    self._active_table_depth = self._table_depth
                    self._active_table_rows = []
            return

        if self._active_table_depth == self._table_depth:
            if tag == "tr":
                self._current_row = []
                self._current_row_highlighted = _is_highlighted_attrs(classes, style)
                return
            if tag in ("td", "th") and self._current_row is not None:
                is_hl = self._current_row_highlighted or _is_highlighted_attrs(classes, style)
                self._current_cell = RichCell(
                    text="",
                    is_header=(tag == "th"),
                    is_bold=(self._bold_depth > 0),
                    is_highlighted=is_hl,
                    rowspan=_parse_span(attrs.get("rowspan")),
                    colspan=_parse_span(attrs.get("colspan")),
                )
                self._cell_text_buf = []
                return

        if tag == "br":
            if self._current_cell is not None:
                self._cell_text_buf.append(" ")
            elif self._current_li is not None:
                self._li_text_buf.append(" ")
            return

        # Top-level lists outside tables
        if self._table_depth == 0 and not self._in_skipped_section():
            if tag in ("ul", "ol"):
                self._list_depth += 1
                if self._list_depth == 1:
                    self._active_list_items = []
                return
            if tag == "li" and self._list_depth == 1:
                self._current_li = RichCell(
                    text="",
                    is_bold=(self._bold_depth > 0),
                    is_highlighted=_is_highlighted_attrs(classes, style),
                )
                self._li_text_buf = []
                return

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("style", "script"):
            self._in_style_or_script = max(0, self._in_style_or_script - 1)
            return
        if self._in_style_or_script > 0:
            return

        if self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if tag in ("h2", "h3", "h4") and self._in_heading:
            heading = _clean_text("".join(self._heading_buf))
            if heading:
                self._current_section = heading
            self._in_heading = False
            self._heading_buf = []
            return

        if tag in ("b", "strong"):
            self._bold_depth = max(0, self._bold_depth - 1)
            return

        if tag == "a" and self._active_link_href is not None:
            link_text = _clean_text("".join(self._active_link_buf))
            url, is_wiki = self._resolve_href(self._active_link_href)
            if link_text and not link_text.startswith("["):
                lnk = CellLink(
                    text=link_text,
                    url=url,
                    is_wiki=is_wiki,
                    is_redlink=self._active_link_red,
                )
                if self._current_cell is not None:
                    self._current_cell.links.append(lnk)
                elif self._current_li is not None:
                    self._current_li.links.append(lnk)
            self._active_link_href = None
            self._active_link_red = False
            self._active_link_buf = []
            return

        if self._active_table_depth == self._table_depth:
            if tag in ("td", "th") and self._current_cell is not None:
                text = _clean_text("".join(self._cell_text_buf))
                self._current_cell.text = text
                if WINNER_SYMBOL_RE.search(text):
                    self._current_cell.has_winner_symbol = True
                if self._current_row is not None:
                    self._current_row.append(self._current_cell)
                self._current_cell = None
                self._cell_text_buf = []
                return
            if tag == "tr" and self._current_row is not None:
                if self._current_row:
                    self._active_table_rows.append(self._current_row)
                self._current_row = None
                self._current_row_highlighted = False
                return

        if tag == "table":
            if self._active_table_depth == self._table_depth:
                headers, data_rows = _expand_table_grid(self._active_table_rows)
                if data_rows:
                    self._table_counter += 1
                    self.blocks.append(
                        ExtractedBlock(
                            block_id=f"TABLE_{self._table_counter}",
                            block_type="table",
                            section=self._current_section,
                            headers=headers,
                            rows=data_rows,
                        )
                    )
                self._active_table_depth = None
                self._active_table_rows = []
            self._table_depth = max(0, self._table_depth - 1)
            return

        if self._table_depth == 0:
            if tag == "li" and self._list_depth == 1 and self._current_li is not None:
                text = _clean_text("".join(self._li_text_buf))
                if text:
                    self._current_li.text = text
                    if WINNER_SYMBOL_RE.search(text):
                        self._current_li.has_winner_symbol = True
                    self._active_list_items.append(self._current_li)
                self._current_li = None
                self._li_text_buf = []
                return
            if tag in ("ul", "ol") and self._list_depth > 0:
                if self._list_depth == 1 and self._active_list_items:
                    self._list_counter += 1
                    self.blocks.append(
                        ExtractedBlock(
                            block_id=f"LIST_{self._list_counter}",
                            block_type="list",
                            section=self._current_section,
                            headers=["Item"],
                            rows=[[item] for item in self._active_list_items],
                        )
                    )
                    self._active_list_items = []
                self._list_depth -= 1
                return

    def handle_data(self, data: str) -> None:
        if self._in_style_or_script > 0 or self._skip_depth > 0:
            return
        if self._in_heading:
            self._heading_buf.append(data)
            return
        if self._active_link_href is not None:
            self._active_link_buf.append(data)
        if self._current_cell is not None:
            if self._bold_depth > 0 and data.strip():
                self._current_cell.is_bold = True
            self._cell_text_buf.append(data)
            return
        if self._current_li is not None:
            if self._bold_depth > 0 and data.strip():
                self._current_li.is_bold = True
            self._li_text_buf.append(data)


def extract_wiki_blocks(
    html: str,
    *,
    lang: str = "en",
    page_title: str = "",
    page_url: str = "",
) -> list[ExtractedBlock]:
    """Extract all rich table and list blocks from parsed Wikipedia HTML."""
    parser = _RichWikiHTMLParser(lang=lang)
    parser.feed(html)
    parser.close()
    for blk in parser.blocks:
        blk.page_title = page_title
        blk.page_url = page_url
    return parser.blocks
