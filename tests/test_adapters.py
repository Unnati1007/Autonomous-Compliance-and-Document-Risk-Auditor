"""Unit tests for multi-dataset harmonization adapters (CUAD, ContractNLI, ICAT, Indian)."""

import json
from pathlib import Path

from src.data.adapters import (
    ContractNLIAdapter,
    CUADAdapter,
    CustomIndianAdapter,
    ICATAdapter,
)


def test_cuad_adapter(mini_squad_file: Path):
    adapter = CUADAdapter()
    docs = adapter.load(mini_squad_file)
    assert len(docs) == 2
    sample = next(iter(docs.values()))
    assert sample.source_dataset == "cuad"
    assert sample.jurisdiction == "US"


def test_contract_nli_adapter(tmp_path: Path):
    nli_payload = {
        "labels": {
            "nda-1": {
                "short_description": "Survival of obligations",
                "hypothesis": "Some obligations of Agreement may survive termination.",
            },
            "nda-2": {
                "short_description": "No reverse engineering",
                "hypothesis": "Receiving Party shall not reverse engineer any Confidential Information.",
            },
        },
        "documents": [
            {
                "id": "nda_doc_01",
                "file_name": "Mutual_NDA_2024.txt",
                "text": "Obligations of confidentiality shall survive termination for 3 years. No other restrictions apply.",
                "spans": [[0, 69], [70, 99]],
                "annotation_sets": [
                    {
                        "annotations": {
                            "nda-1": {"choice": "Entailment", "spans": [0]},
                            "nda-2": {"choice": "NotMentioned", "spans": []},
                        }
                    }
                ],
            }
        ],
    }
    nli_file = tmp_path / "contract_nli.json"
    nli_file.write_text(json.dumps(nli_payload), encoding="utf-8")

    adapter = ContractNLIAdapter()
    docs = adapter.load(nli_file)
    assert "nda_doc_01" in docs
    doc = docs["nda_doc_01"]
    assert doc.source_dataset == "contract_nli"
    assert doc.doc_type == "nda"

    ann_surv = doc.annotations["Survival of obligations"]
    assert ann_surv.is_present is True
    assert ann_surv.nli_label == "Entailment"
    assert ann_surv.task_type == "nli_compliance"
    assert len(ann_surv.evidence_spans) == 1
    assert "survive termination" in ann_surv.evidence_spans[0].text

    ann_rev = doc.annotations["No reverse engineering"]
    assert ann_rev.is_present is False
    assert ann_rev.nli_label == "NotMentioned"


def test_icat_adapter(tmp_path: Path):
    icat_csv = (
        "case_id,category,clause_text\n"
        "SC_2022_001,Arbitration,\"Any dispute arising hereunder shall be referred to sole arbitrator in Mumbai under Arbitration and Conciliation Act 1996.\"\n"
        "SC_2022_001,Liquidated Damages,\"Party in default shall pay INR 5,00,000 as genuine pre-estimate of damages.\"\n"
    )
    icat_file = tmp_path / "icat_sample.csv"
    icat_file.write_text(icat_csv, encoding="utf-8")

    adapter = ICATAdapter()
    docs = adapter.load(icat_file)
    assert "SC_2022_001" in docs
    doc = docs["SC_2022_001"]
    assert doc.source_dataset == "icat"
    assert doc.jurisdiction == "India"
    assert doc.doc_type == "adjudicated_text"
    assert "Arbitration" in doc.annotations
    assert "Liquidated Damages" in doc.annotations
    assert "Mumbai" in doc.text


def test_custom_indian_adapter(tmp_path: Path):
    indian_payload = [
        {
            "id": "IND_VENDOR_01",
            "title": "IT Services MSA - Bengaluru",
            "text": "This MSA is governed by the laws of India. Courts in Bengaluru shall have exclusive jurisdiction. Stamp duty shall be borne by Vendor.",
            "annotations": {
                "Governing Law": {"is_present": True, "answers": ["laws of India"]},
                "Stamp Duty & Enforceability": {"is_present": True, "answers": ["Stamp duty shall be borne by Vendor"]},
            },
        }
    ]
    ind_file = tmp_path / "indian_contracts.json"
    ind_file.write_text(json.dumps(indian_payload), encoding="utf-8")

    adapter = CustomIndianAdapter()
    docs = adapter.load(ind_file)
    assert "IND_VENDOR_01" in docs
    doc = docs["IND_VENDOR_01"]
    assert doc.jurisdiction == "India"
    assert doc.annotations["Governing Law"].evidence_spans[0].text == "laws of India"
