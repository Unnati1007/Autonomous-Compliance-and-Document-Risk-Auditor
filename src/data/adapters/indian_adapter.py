"""Custom Indian Commercial Contract benchmark adapter."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.data.adapters.base import BaseDatasetAdapter
from src.data.schema import ClauseAnnotation, ContractDocument, EvidenceSpan

logger = logging.getLogger(__name__)


class CustomIndianAdapter(BaseDatasetAdapter):
    """Loads curated Indian vendor/tender contracts labeled in canonical JSON format."""

    dataset_name = "custom_indian"

    def load(
        self,
        source_path: Union[str, Path],
        max_documents: Optional[int] = None,
    ) -> Dict[str, ContractDocument]:
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"Custom Indian benchmark file not found: {path}")

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            payload = json.load(f)

        items: List[Dict[str, Any]] = payload if isinstance(payload, list) else payload.get("documents", [])
        documents: Dict[str, ContractDocument] = {}

        for idx, item in enumerate(items):
            if max_documents is not None and len(documents) >= max_documents:
                break

            doc_id = str(item.get("id") or f"indian_contract_{idx}").strip()
            title = str(item.get("title") or doc_id).strip()
            text = item.get("text", "")

            annotations: Dict[str, ClauseAnnotation] = {}
            for cat_name, anno_data in item.get("annotations", {}).items():
                answers = anno_data.get("answers", [])
                spans: List[EvidenceSpan] = []
                for ans in answers:
                    if ans and ans in text:
                        start_c = text.index(ans)
                        spans.append(
                            EvidenceSpan(text=ans, start_char=start_c, end_char=start_c + len(ans))
                        )
                annotations[cat_name] = ClauseAnnotation(
                    contract_id=doc_id,
                    category_name=cat_name,
                    is_present=bool(anno_data.get("is_present", len(answers) > 0)),
                    task_type=anno_data.get("task_type", "span_extraction"),
                    answers=answers,
                    evidence_spans=spans,
                )

            documents[doc_id] = ContractDocument(
                id=doc_id,
                title=title,
                text=text,
                source_dataset=self.dataset_name,
                jurisdiction="India",
                doc_type=item.get("doc_type", "vendor_msa"),
                annotations=annotations,
                metadata=item.get("metadata", {}),
            )

        logger.info("Loaded %d custom Indian contracts from %s", len(documents), path)
        return documents
