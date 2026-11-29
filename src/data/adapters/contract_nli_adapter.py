"""ContractNLI dataset adapter for NDA policy compliance (Entailment/Contradiction/NotMentioned)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.data.adapters.base import BaseDatasetAdapter
from src.data.schema import ClauseAnnotation, ContractDocument, EvidenceSpan

logger = logging.getLogger(__name__)

# Official ContractNLI label normalization map (supports both newer and BERT legacy codes)
NLI_LABEL_MAP = {
    "entailment": "Entailment",
    "true": "Entailment",
    "contradiction": "Contradiction",
    "false": "Contradiction",
    "notmentioned": "NotMentioned",
    "not_mentioned": "NotMentioned",
    "na": "NotMentioned",
}


class ContractNLIAdapter(BaseDatasetAdapter):
    """Parses Stanford ContractNLI JSON files into canonical ContractDocument objects.

    Supports both official ContractNLI JSON format (`documents` + `labels` dict)
    and HuggingFace-flattened JSON/JSONL records.
    """

    dataset_name = "contract_nli"

    def load(
        self,
        source_path: Union[str, Path],
        max_documents: Optional[int] = None,
    ) -> Dict[str, ContractDocument]:
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"ContractNLI file not found: {path}")

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            payload = json.load(f)

        # Extract label hypothesis metadata (e.g. {"nda-1": {"short_description": "...", "hypothesis": "..."}})
        labels_meta: Dict[str, Dict[str, Any]] = payload.get("labels", {})
        raw_docs: List[Dict[str, Any]] = payload.get("documents", [])
        if not raw_docs and isinstance(payload, list):
            raw_docs = payload

        documents: Dict[str, ContractDocument] = {}

        for idx, item in enumerate(raw_docs):
            if max_documents is not None and len(documents) >= max_documents:
                break

            doc_id = str(item.get("id", f"contract_nli_{idx}")).strip()
            title = str(item.get("file_name") or item.get("title") or doc_id).strip()
            text = item.get("text", "")
            raw_spans: List[List[int]] = item.get("spans", [])

            # Parse annotations across annotation_sets (usually 1 annotator set in test/dev)
            annotations: Dict[str, ClauseAnnotation] = {}
            ann_sets = item.get("annotation_sets", [])
            raw_ann_map: Dict[str, Dict[str, Any]] = {}

            if ann_sets and isinstance(ann_sets, list):
                raw_ann_map = ann_sets[0].get("annotations", {})
            elif isinstance(item.get("annotations"), dict):
                raw_ann_map = item["annotations"]

            for hyp_key, ann_data in raw_ann_map.items():
                choice_raw = str(ann_data.get("choice", "NotMentioned")).strip().lower()
                nli_label = NLI_LABEL_MAP.get(choice_raw, "NotMentioned")

                meta = labels_meta.get(hyp_key, {})
                cat_name = meta.get("short_description") or meta.get("hypothesis") or hyp_key
                hyp_text = meta.get("hypothesis", cat_name)

                span_indices = ann_data.get("spans", [])
                evidence_spans: List[EvidenceSpan] = []
                answers: List[str] = []

                for sp_idx in span_indices:
                    if isinstance(sp_idx, int) and 0 <= sp_idx < len(raw_spans):
                        start_c, end_c = raw_spans[sp_idx][0], raw_spans[sp_idx][1]
                        if 0 <= start_c <= end_c <= len(text):
                            ev_text = text[start_c:end_c]
                            evidence_spans.append(
                                EvidenceSpan(text=ev_text, start_char=start_c, end_char=end_c)
                            )
                            answers.append(ev_text)

                is_present = nli_label in {"Entailment", "Contradiction"}

                annotations[cat_name] = ClauseAnnotation(
                    contract_id=doc_id,
                    category_name=cat_name,
                    is_present=is_present,
                    task_type="nli_compliance",
                    nli_label=nli_label,
                    answers=answers if answers else ([nli_label] if is_present else []),
                    evidence_spans=evidence_spans,
                    raw_question=hyp_text,
                )

            documents[doc_id] = ContractDocument(
                id=doc_id,
                title=title,
                text=text,
                source_dataset=self.dataset_name,
                jurisdiction="US",
                doc_type="nda",
                annotations=annotations,
                metadata={"source_file": str(path), "total_spans": len(raw_spans)},
            )

        logger.info("Loaded %d documents from ContractNLI file %s", len(documents), path)
        return documents
