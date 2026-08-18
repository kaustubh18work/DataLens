from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentProfile:
    pages: int
    text_characters: int
    has_text: bool


def profile_pdf(file_obj) -> DocumentProfile:
    import pymupdf

    file_obj.seek(0)
    document = pymupdf.open(stream=file_obj.read(), filetype="pdf")
    text = "\n".join(page.get_text() for page in document)
    return DocumentProfile(
        pages=len(document),
        text_characters=len(text),
        has_text=bool(text.strip()),
    )
