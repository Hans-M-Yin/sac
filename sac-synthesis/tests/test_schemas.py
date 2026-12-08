"""Smoke and isolation tests for sac.schemas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sac.schemas import (
    BehaviorLabel,
    CandidateCheck,
    CandidateVerdict,
    CodeEvidenceSnippet,
    EntityRef,
    EvidenceBundle,
    EvidenceItem,
    ExecutionMode,
    HeavyEdgeRecord,
    NodeType,
    ProbeBucket,
    ProbeGold,
    ProbePrompt,
    RelationArchetype,
    SetMember,
    SetNode,
    ShortcutAudit,
    TraceAnnotation,
    TraceRecord,
    UsageMetrics,
)


def test_set_node_and_heavy_edge_serialization() -> None:
    set_node = SetNode.create(
        "Category:Example_Set",
        source_type="wiki_category",
        source_url="https://en.wikipedia.org/wiki/Category:Example_Set",
        definition="Direct members of Example_Set as of 2026-12-03",
        include_subcategories=False,
        members=[
            SetMember.create("Item A", url="https://en.wikipedia.org/wiki/Item_A"),
            SetMember.create("Item B", url="https://en.wikipedia.org/wiki/Item_B"),
        ],
    )
    assert set_node.member_count == 2
    assert set_node.to_dict()["node_type"] == "set"

    dst = EntityRef.create("Item B", canonical_url="https://en.wikipedia.org/wiki/Item_B")
    edge = HeavyEdgeRecord.create(
        set_node.set_id,
        NodeType.SET,
        dst,
        archetype=RelationArchetype.CROSS_SOURCE_ALIGNMENT,
        relation_nl="member appearing in Registry X with status active as of 2025",
        scope_and_criteria={"time_window": "2025", "tie_breaking": "unique"},
        set_node_id=set_node.set_id,
        candidate_checks=[
            CandidateCheck(candidate_name="Item A", verdict=CandidateVerdict.NOT_SATISFIED),
            CandidateCheck(candidate_name="Item B", verdict=CandidateVerdict.SATISFIED),
        ],
        evidence_bundle=EvidenceBundle(
            oracle_evidence=[
                EvidenceItem.create(
                    "https://registry.example.org/table",
                    source_kind="html_table",
                    locator="row 14",
                    quote="Item B | active | 2025",
                )
            ]
        ),
        expected_processing_hypothesis="Join set members against external HTML table.",
    )
    payload = json.loads(json.dumps(edge.to_dict(), ensure_ascii=False))
    assert payload["archetype"] == "cross_source_alignment"
    assert payload["candidate_checks"][0]["verdict"] == "not_satisfied"
    assert payload["shortcut_audit"]["has_shortcut"] is False


def test_probe_prompt_isolation_and_metrics() -> None:
    prompt = ProbePrompt.create(
        "hedge_1234",
        archetype=RelationArchetype.STRUCTURED_ARTIFACT_SLICE,
        question="Among direct members of X, which entry satisfies condition Y?",
    )
    prompt_dict = prompt.to_dict()
    assert "gold_answer" not in prompt_dict
    assert "oracle_evidence" not in prompt_dict

    gold = ProbeGold(
        probe_id=prompt.probe_id,
        edge_id=prompt.edge_id,
        gold_answer="Item B",
        acceptable_aliases=["B"],
    )
    assert gold.probe_id == prompt.probe_id

    metrics = UsageMetrics(
        input_tokens=1000,
        output_tokens=200,
        aux_input_tokens=300,
        aux_output_tokens=50,
    )
    assert metrics.total_input_tokens == 1300
    assert metrics.total_output_tokens == 250
    assert metrics.total_tokens == 1550

    trace = TraceRecord.create(
        prompt.probe_id,
        mode=ExecutionMode.MINIMAL_SAC,
        model_name="teacher-placeholder",
    )
    ann = TraceAnnotation(
        probe_id=prompt.probe_id,
        trace_id=trace.trace_id,
        mode=ExecutionMode.MINIMAL_SAC,
        answer_correct=True,
        evidence_supported=True,
        code_ran_ok=True,
        code_output_used=True,
        behavior_labels=[BehaviorLabel.DATA_PROCESSING],
        snippets=[
            CodeEvidenceSnippet(
                input_material_ref="page_deadbeef",
                generated_code="rows = [r for r in table if r['status'] == 'active']",
                execution_output="['Item B']",
                subsequent_usage="Selected Item B as final answer.",
            )
        ],
        paired_bucket=ProbeBucket.B_SAC_ADVANTAGE,
    )
    assert ann.to_dict()["paired_bucket"] == "B_sac_advantage"
    assert ShortcutAudit(direct_search_solved=True).has_shortcut is True


if __name__ == "__main__":
    test_set_node_and_heavy_edge_serialization()
    test_probe_prompt_isolation_and_metrics()
    print("sac.schemas tests passed")

