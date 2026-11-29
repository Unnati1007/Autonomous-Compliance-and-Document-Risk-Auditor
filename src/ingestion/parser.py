"""Stage 2: Hierarchical legal contract structural parser and clause-aware chunker."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field

from src.config import get_settings
from src.ingestion.extractor import PageContent


# Patterns matching legal document hierarchy headings
ARTICLE_PATTERN = re.compile(
    r"^\s*(?:ARTICLE|PART|EXHIBIT|SCHEDULE)\s+([IVXLCDM]+|\d+)\b[:.\-\s]*(.*)$",
    re.IGNORECASE,
)
SECTION_PATTERN = re.compile(
    r"^\s*(?:Section\s+)?(\d+(?:\.\d+)+[.):]?|\d+[.):])\s+([A-Z][^\n]{2,100})$"
)
UPPERCASE_HEADING_PATTERN = re.compile(
    r"^\s*([A-Z][A-Z0-9\s,&/\-]{3,75})\.?\s*$"
)


class ParsedSection(BaseModel):
    """Represents a structurally bounded contract section with hierarchy and exact offsets."""

    section_index: int
    section_number: Optional[str] = None
    heading: Optional[str] = None
    parent_heading: Optional[str] = None
    page_start: int = 1
    page_end: int = 1
    char_start: int = 0
    char_end: int = 0
    content: str
    token_count: int = 0

    def formatted_context(self) -> str:
        """Returns section content prefixed with hierarchical heading context for retrieval/LLM."""
        prefix_parts = []
        if self.parent_heading:
            prefix_parts.append(self.parent_heading)
        if self.section_number or self.heading:
            head = " ".join(p for p in [self.section_number, self.heading] if p)
            prefix_parts.append(head)
        if prefix_parts and not self.content.startswith(prefix_parts[-1]):
            return f"[{' > '.join(prefix_parts)}]\n{self.content}"
        return self.content


class HierarchicalContractParser:
    """Parses raw contract text or pages into clause-preserving hierarchical sections.

    Prevents the 'chunk fragmentation trap' of naive fixed-size splitting by:
    1. Detecting Article / Section boundaries.
    2. Propagating parent Article headings onto child sections.
    3. Subdividing oversized sections along sentence boundaries with controlled overlap.
    4. Tracking exact character offsets and page numbers.
    """

    def __init__(
        self,
        max_chars: Optional[int] = None,
        overlap_chars: Optional[int] = None,
    ):
        settings = get_settings()
        self.max_chars = max_chars or settings.CHUNK_MAX_CHARS
        self.overlap_chars = overlap_chars or settings.CHUNK_OVERLAP_CHARS

    def parse_text(self, full_text: str, page_number: int = 1) -> List[ParsedSection]:
        """Parses a single raw contract string into hierarchical sections."""
        return self.parse_pages([PageContent(page_number=page_number, text=full_text)])

    def parse_pages(self, pages: List[PageContent]) -> List[ParsedSection]:
        """Parses page-indexed contract text while preserving page attribution."""
        if not pages:
            return []

        raw_blocks: List[dict] = []
        current_article: Optional[str] = None
        current_sec_num: Optional[str] = None
        current_heading: Optional[str] = "Preamble"
        buffer_lines: List[str] = []
        buffer_page_start = pages[0].page_number
        buffer_page_end = pages[0].page_number
        buffer_char_start = 0
        global_cursor = 0

        def _flush_block(end_cursor: int) -> None:
            text_body = "\n".join(buffer_lines).strip()
            if text_body:
                raw_blocks.append(
                    {
                        "section_number": current_sec_num,
                        "heading": current_heading,
                        "parent_heading": current_article,
                        "page_start": buffer_page_start,
                        "page_end": buffer_page_end,
                        "char_start": buffer_char_start,
                        "char_end": end_cursor,
                        "content": text_body,
                    }
                )

        for page in pages:
            lines = page.text.splitlines()
            for line in lines:
                line_len = len(line) + 1  # +1 for newline
                stripped = line.strip()

                art_match = ARTICLE_PATTERN.match(stripped) if stripped else None
                sec_match = SECTION_PATTERN.match(stripped) if stripped else None
                upper_match = (
                    UPPERCASE_HEADING_PATTERN.match(stripped)
                    if stripped and len(stripped.split()) <= 8 and not stripped.endswith(",")
                    else None
                )

                if art_match:
                    _flush_block(global_cursor)
                    buffer_lines = [line]
                    art_num = f"Article {art_match.group(1)}"
                    art_title = art_match.group(2).strip()
                    current_article = f"{art_num}: {art_title}" if art_title else art_num
                    current_sec_num = art_num
                    current_heading = art_title or art_num
                    buffer_page_start = page.page_number
                    buffer_page_end = page.page_number
                    buffer_char_start = global_cursor
                elif sec_match:
                    _flush_block(global_cursor)
                    buffer_lines = [line]
                    sec_num_clean = sec_match.group(1).rstrip(".):")
                    current_sec_num = f"Section {sec_num_clean}"
                    current_heading = sec_match.group(2).strip()
                    buffer_page_start = page.page_number
                    buffer_page_end = page.page_number
                    buffer_char_start = global_cursor
                elif upper_match and len(buffer_lines) > 1:
                    _flush_block(global_cursor)
                    buffer_lines = [line]
                    current_sec_num = None
                    current_heading = upper_match.group(1).strip().title()
                    buffer_page_start = page.page_number
                    buffer_page_end = page.page_number
                    buffer_char_start = global_cursor
                else:
                    if not buffer_lines:
                        buffer_page_start = page.page_number
                        buffer_char_start = global_cursor
                    buffer_lines.append(line)
                    buffer_page_end = page.page_number

                global_cursor += line_len

        _flush_block(global_cursor)

        # Subdivide oversized sections gracefully while maintaining headings and offsets
        final_sections: List[ParsedSection] = []
        idx = 0
        for blk in raw_blocks:
            sub_chunks = self._split_oversized_block(blk["content"], blk["char_start"])
            for chunk_text, c_start, c_end in sub_chunks:
                final_sections.append(
                    ParsedSection(
                        section_index=idx,
                        section_number=blk["section_number"],
                        heading=blk["heading"],
                        parent_heading=blk["parent_heading"],
                        page_start=blk["page_start"],
                        page_end=blk["page_end"],
                        char_start=c_start,
                        char_end=c_end,
                        content=chunk_text,
                        token_count=max(1, len(chunk_text.split())),
                    )
                )
                idx += 1

        return final_sections

    def _split_oversized_block(self, text: str, base_offset: int) -> List[Tuple[str, int, int]]:
        """Splits a section exceeding max_chars cleanly on sentence/whitespace boundaries."""
        if len(text) <= self.max_chars:
            return [(text, base_offset, base_offset + len(text))]

        chunks: List[Tuple[str, int, int]] = []
        start = 0
        n = len(text)

        while start < n:
            end = min(n, start + self.max_chars)
            if end < n:
                # Look back for sentence boundary or newline
                split_pt = max(
                    text.rfind(". ", start + self.max_chars // 2, end),
                    text.rfind("\n", start + self.max_chars // 2, end),
                )
                if split_pt != -1:
                    end = split_pt + 1

            chunk_str = text[start:end].strip()
            if chunk_str:
                chunks.append((chunk_str, base_offset + start, base_offset + end))

            if end >= n:
                break
            next_start = max(start + 1, end - self.overlap_chars)
            start = next_start

        return chunks
