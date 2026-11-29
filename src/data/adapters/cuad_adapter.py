"""CUAD dataset adapter mapping SQuAD JSON / CSV into canonical ContractDocument records."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

from src.config import get_settings
from src.data.adapters.base import BaseDatasetAdapter
from src.data.loader import CUADLoader
from src.data.schema import ContractDocument


class CUADAdapter(BaseDatasetAdapter):
    """Adapter wrapping CUADLoader for unified multi-dataset workflows."""

    dataset_name = "cuad"

    def __init__(
        self,
        target_categories: Optional[List[str]] = None,
        config_path: Optional[Union[str, Path]] = None,
    ):
        settings = get_settings()
        cfg = config_path or settings.CUAD_CATEGORIES_CONFIG_PATH
        self.loader = CUADLoader(target_categories=target_categories, config_path=cfg)

    def load(
        self,
        source_path: Union[str, Path],
        max_documents: Optional[int] = None,
    ) -> Dict[str, ContractDocument]:
        path = Path(source_path)
        if path.suffix.lower() == ".json":
            docs = self.loader.parse_squad_json(path, max_documents=max_documents)
        elif path.suffix.lower() == ".csv":
            docs = self.loader.parse_master_clauses_csv(path, max_documents=max_documents)
        else:
            raise ValueError(f"Unsupported CUAD file format: {path.suffix}")

        for doc in docs.values():
            doc.source_dataset = self.dataset_name
            doc.jurisdiction = "US"
            doc.doc_type = "commercial_agreement"
        return docs
