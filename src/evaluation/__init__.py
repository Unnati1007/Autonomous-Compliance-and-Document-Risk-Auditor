"""Evaluation metrics, benchmarking runners, risk scoring, and reporting tools."""

from src.evaluation.metrics import (
    CategoryMetrics,
    AggregateMetrics,
    calculate_precision_recall_f1,
    compute_evidence_span_overlap,
    compute_macro_average,
    compute_micro_average,
)
from src.evaluation.evaluator import (
    ExtractionEvaluator,
    EvaluationReport,
    ErrorExamples,
)
from src.evaluation.risk_scorer import (
    DeterministicRiskScorer,
    ContractRiskScore,
    RiskBreakdownItem,
)

__all__ = [
    "CategoryMetrics",
    "AggregateMetrics",
    "calculate_precision_recall_f1",
    "compute_evidence_span_overlap",
    "compute_macro_average",
    "compute_micro_average",
    "ExtractionEvaluator",
    "EvaluationReport",
    "ErrorExamples",
    "DeterministicRiskScorer",
    "ContractRiskScore",
    "RiskBreakdownItem",
]
