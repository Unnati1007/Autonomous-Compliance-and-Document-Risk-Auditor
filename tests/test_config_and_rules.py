"""Unit tests for centralized environment settings and expanded 31-rule taxonomy."""

from pathlib import Path
import yaml

from src.config import Settings, get_settings


def test_env_example_and_settings_alignment():
    env_example = Path(".env.example")
    assert env_example.is_file(), ".env.example must exist for GitHub repository safety."

    content = env_example.read_text(encoding="utf-8")
    required_keys = [
        "CUAD_ZENODO_URL",
        "CONTRACT_NLI_DATASET_URL",
        "ICAT_HF_DATASET_URL",
        "DATABASE_URL",
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "CHUNK_MAX_CHARS",
        "VERIFIER_FUZZY_THRESHOLD",
    ]
    for key in required_keys:
        assert key in content, f"Missing '{key}' in .env.example"

    settings = get_settings()
    assert isinstance(settings, Settings)
    assert "zenodo.org" in settings.CUAD_ZENODO_URL
    assert settings.CHUNK_MAX_CHARS > 0


def test_expanded_contract_rules_taxonomy():
    rules_path = Path("configs/contract_rules.yaml")
    assert rules_path.is_file()

    with open(rules_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    rules = data.get("rules", [])
    assert len(rules) == 32
    assert "severity_weights" in data

    rule_codes = {r["rule_code"] for r in rules}
    assert len(rule_codes) == 32, "Rule codes must be unique."

    tiers = {r["tier"] for r in rules}
    assert tiers == {
        "identity_term",
        "financial_liability",
        "operational_commercial",
        "ip_privacy",
        "dispute_jurisdiction",
    }

    # Verify Indian jurisdiction & critical liability coverage
    names = {r["name"] for r in rules}
    for expected in [
        "Indemnification Scope",
        "Consequential Damages Waiver",
        "Data Protection & Privacy",
        "Dispute Resolution & Arbitration",
        "Stamp Duty & Enforceability",
        "Cap on Liability",
    ]:
        assert expected in names
