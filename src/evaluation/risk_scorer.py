"""Stage 8: Deterministic, auditable contract risk scoring engine."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union
import yaml
from pydantic import BaseModel, Field

from src.config import get_settings
from src.extraction.schema import ExtractionResult, ExtractionStatus


class RiskBreakdownItem(BaseModel):
    """Single risk contribution item for explainable audit reports."""

    rule_code: str
    category: str
    severity: str
    points: float
    status: str
    is_verified: bool
    reason: str


class ContractRiskScore(BaseModel):
    """Deterministic risk score and explainable breakdown for a contract."""

    document_id: str
    overall_score: float = Field(..., ge=0.0, le=100.0)
    risk_tier: str  # LOW, MEDIUM, HIGH, CRITICAL
    total_rules_evaluated: int
    critical_flags: int
    breakdown: List[RiskBreakdownItem] = Field(default_factory=list)


class DeterministicRiskScorer:
    """Computes transparent, reproducible risk scores using YAML-defined severity weights."""

    def __init__(self, rules_config_path: Optional[Union[str, Path]] = None):
        settings = get_settings()
        path = Path(rules_config_path or settings.RULES_CONFIG_PATH)

        self.severity_weights: Dict[str, float] = {
            "CRITICAL": 25.0,
            "HIGH": 15.0,
            "MEDIUM": 8.0,
            "LOW": 3.0,
        }
        self.rule_meta: Dict[str, dict] = {}

        if path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if "severity_weights" in data:
                self.severity_weights = {
                    k: float(v) for k, v in data["severity_weights"].items()
                }
            for rule in data.get("rules", []):
                self.rule_meta[rule["name"].lower()] = rule

    def score(
        self,
        document_id: str,
        findings: List[ExtractionResult],
    ) -> ContractRiskScore:
        """Scores a list of validated ExtractionResults deterministically."""
        total_points = 0.0
        max_possible = 0.0
        critical_flags = 0
        breakdown: List[RiskBreakdownItem] = []

        # Clauses whose PRESENCE increases risk (e.g., Uncapped Liability, Non-Compete)
        presence_risk_categories = {
            "uncapped liability",
            "liquidated damages",
            "non-compete",
            "exclusivity",
            "most favored nation",
            "change of control",
        }

        for finding in findings:
            cat_key = finding.category.lower()
            meta = self.rule_meta.get(cat_key, {})
            severity = meta.get("severity", "MEDIUM")
            rule_code = meta.get("rule_code", "CUSTOM")
            weight = self.severity_weights.get(severity, 8.0)
            max_possible += weight

            points = 0.0
            reason = "Compliant / Neutral"

            if finding.status == ExtractionStatus.UNCERTAIN:
                points = weight * 0.5
                reason = "Unverified extraction requires human legal review."
            elif cat_key in presence_risk_categories:
                if finding.is_found():
                    points = weight * max(0.5, finding.confidence)
                    reason = f"High-risk clause '{finding.category}' detected."
                    if severity == "CRITICAL":
                        critical_flags += 1
            else:
                # Protective clauses (e.g., Cap on Liability, Governing Law, Insurance)
                if not finding.is_found():
                    points = weight * 0.75
                    reason = f"Missing expected protection/metadata: '{finding.category}'."
                    if severity == "CRITICAL":
                        critical_flags += 1

            total_points += points
            if points > 0:
                breakdown.append(
                    RiskBreakdownItem(
                        rule_code=rule_code,
                        category=finding.category,
                        severity=severity,
                        points=round(points, 2),
                        status=finding.status.value,
                        is_verified=finding.is_verified,
                        reason=reason,
                    )
                )

        normalized_score = (
            min(100.0, round((total_points / max_possible) * 100.0, 2))
            if max_possible > 0
            else 0.0
        )

        if normalized_score >= 65.0 or critical_flags >= 2:
            tier = "CRITICAL"
        elif normalized_score >= 40.0 or critical_flags == 1:
            tier = "HIGH"
        elif normalized_score >= 20.0:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        return ContractRiskScore(
            document_id=document_id,
            overall_score=normalized_score,
            risk_tier=tier,
            total_rules_evaluated=len(findings),
            critical_flags=critical_flags,
            breakdown=sorted(breakdown, key=lambda b: b.points, reverse=True),
        )
