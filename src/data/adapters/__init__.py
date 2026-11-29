"""Unified multi-dataset adapters harmonizing CUAD, ContractNLI, ICAT, and custom Indian benchmarks."""

from src.data.adapters.base import BaseDatasetAdapter
from src.data.adapters.cuad_adapter import CUADAdapter
from src.data.adapters.contract_nli_adapter import ContractNLIAdapter
from src.data.adapters.icat_adapter import ICATAdapter
from src.data.adapters.indian_adapter import CustomIndianAdapter

__all__ = [
    "BaseDatasetAdapter",
    "CUADAdapter",
    "ContractNLIAdapter",
    "ICATAdapter",
    "CustomIndianAdapter",
]
