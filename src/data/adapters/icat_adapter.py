"""ICAT (Indian Contracts in Adjudicated Texts) dataset adapter."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.data.adapters.base import BaseDatasetAdapter
from src.data.schema import ClauseAnnotation, ContractDocument, EvidenceSpan

logger = logging.getLogger(__name__)


class ICATAdapter(BaseDatasetAdapter):
    """Adapter for ICAT v1 (Indian Contracts in Adjudicated Texts) CSV/JSON/JSONL files.

    Normalizes disputed contract segments extracted from Indian court judgments into
    ContractDocument objects marked with jurisdiction='India' and doc_type='adjudicated_text'.
    """

    dataset_name = "icat"

    def load(
        self,
        source_path: Union[str, Path],
        max_documents: Optional[int] = None,
    ) -> Dict[str, ContractDocument]:
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"ICAT file not found: {path}")

        rows: List[Dict[str, Any]] = []
        suffix = path.suffix.lower()

        if suffix == ".csv":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                rows = list(csv.DictReader(f))
        elif suffix == ".jsonl":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        elif suffix == ".json":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
                rows = data if isinstance(data, list) else data.get("data", [])
        else:
            raise ValueError(f"Unsupported ICAT file extension: {suffix}")

        documents: Dict[str, ContractDocument] = {}

        # Group clauses belonging to the same judgment / case ID
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for idx, row in enumerate(rows):
            case_id = str(
                row.get("case_id")
                or row.get("judgment_id")
                or row.get("document_id")
                or row.get("filename")
                or f"icat_case_{idx}"
            ).strip()
            grouped.setdefault(case_id, []).append(row)

        for case_id, case_rows in grouped.items():
            if max_documents is not None and len(documents) >= max_documents:
                break

            combined_parts: List[str] = []
            annotations: Dict[str, ClauseAnnotation] = {}
            cursor = 0

            for row in case_rows:
                clause_text = str(
                    row.get("clause_text")
                    or row.get("text")
                    or row.get("contract_clause")
                    or ""
                ).strip()
                category = str(
                    row.get("category")
                    or row.get("label")
                    or row.get("clause_type")
                    or "Disputed Clause"
                ).strip()

                if not clause_text:
                    continue

                if combined_parts:
                    combined_parts.append("\n\n")
                    cursor += 2

                start_c = cursor
                combined_parts.append(clause_text)
                cursor += len(clause_text)
                end_c = cursor

                span = EvidenceSpan(text=clause_text, start_char=start_c, end_char=end_c)

                if category in annotations:
                    existing = annotations[category]
                    existing.answers.append(clause_text)
                    existing.evidence_spans.append(span)
                else:
                    annotations[category] = ClauseAnnotation(
                        contract_id=case_id,
                        category_name=category,
                        is_present=True,
                        task_type="dispute_classification",
                        answers=[clause_text],
                        evidence_spans=[span],
                    )

            full_text = "".join(combined_parts)
            documents[case_id] = ContractDocument(
                id=case_id,
                title=case_id,
                text=full_text,
                source_dataset=self.dataset_name,
                jurisdiction="India",
                doc_type="adjudicated_text",
                annotations=annotations,
                metadata={
                    "source_file": str(path),
                    "license_notice": "ICAT v1 is licensed under CC BY-SA 4.0; reference use only.",
                },
            )

        logger.info("Loaded %d adjudicated cases from ICAT file %s", len(documents), path)
        return documents
