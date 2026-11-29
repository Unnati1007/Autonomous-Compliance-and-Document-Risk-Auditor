"""Abstract base adapter for canonical legal dataset ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional, Union

from src.data.schema import ContractDocument


class BaseDatasetAdapter(ABC):
    """Base contract for normalizing heterogeneous legal NLP datasets into ContractDocument."""

    dataset_name: str = "base"

    @abstractmethod
    def load(
        self,
        source_path: Union[str, Path],
        max_documents: Optional[int] = None,
    ) -> Dict[str, ContractDocument]:
        """Loads and normalizes a dataset into canonical ContractDocument objects."""
        pass
