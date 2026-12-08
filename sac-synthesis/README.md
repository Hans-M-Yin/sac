# SaC: Complex Single-Hop Data Synthesis × Search as Code

Standalone zero-dependency Python 3.11+ research codebase for constructing closed, verifiable **Intra-Hop Complexity (Heavy-Edge)** open-web knowledge graphs (`CategoryNode`, `EntityNode`, `ArtifactNode`, and `Edge`) and studying their alignment with **Search as Code (`sac-harness`)** vs. strong fixed-tool ReAct agents.

- **Research Charter & ICML Plan (Feishu)**: https://rcnr6yr2355l.feishu.cn/wiki/SYelwi38rivefokVHn2c54fQnRd

## Project Layout

```text
sac-synthesis/
├── pyproject.toml
├── README.md
├── data/
│   └── seed_phase1/                 # Verified Phase 1 seed sets & sample heavy-edge outputs
│       ├── sets_resolved.jsonl
│       ├── armenian_banks_v2_edges.jsonl
│       ├── armenian_banks_v2_report.md
│       ├── largest_power_plants_v3_edges.jsonl
│       └── largest_power_plants_v3_report.md
├── src/sac/
│   ├── schemas.py                   # Core enums, ProbePrompt/ProbeGold isolation, Trace/Usage schemas
│   ├── nodes.py                     # Unified Node hierarchy (CategoryNode, EntityNode, ArtifactNode)
│   ├── edges.py                     # Unified Edge hierarchy (structural + HEAVY_RELATION)
│   ├── wiki_api.py                  # Keep-Alive MediaWiki API client (en/zh, Dynamic list filter)
│   ├── html_blocks.py               # Pure-stdlib Wikipedia table/list block parser
│   ├── set_miner.py                 # Dual-track (Track B primary + Track A leaf) SetNode miner
│   ├── wiki_resolver.py             # Two-stage Wikipedia entity URL resolver
│   ├── evidence_store.py            # Local SHA-256 EvidenceVault + CLI (`sac_tool.py`)
│   ├── mini_wiki_validator.py       # Zero-trust verbatim quote & ±450-char entity co-occurrence validator
│   ├── codex_researcher.py          # Codex-backed Research Agent for 400–600w grounded EntityMiniWikis
│   ├── node_materializer.py         # SetNode -> CategoryNode + EntityNodes (wiki/mini_wiki/stub) + ArtifactNodes
│   ├── low_salience_table.py        # Zero-trust fact-table validator & balanced non-numeric/numeric operator engine
│   └── heavy_edge_builder.py        # Dual-source fact harvester + verified Heavy-Edge builder
├── scripts/
│   ├── discover_broad_sets.py       # Broad zero-memory dual-track SetNode discovery
│   ├── resolve_set_members.py       # Two-stage Wikipedia entity resolver runner
│   ├── run_mini_wiki_demo.py        # Codex EntityMiniWiki builder for unlinked long-tail members
│   ├── materialize_category_nodes.py# Materialize CategoryNode + EntityNodes + ArtifactNodes snapshot
│   └── discover_heavy_edges.py      # Build verified non-numeric + numeric Heavy Edges
└── tests/                           # Offline zero-network unit tests
```

## Quick Verification (Offline)

```bash
python3 tests/test_schemas.py
python3 tests/test_nodes.py
python3 tests/test_html_blocks_and_miner.py
python3 tests/test_wiki_resolver.py
python3 tests/test_mini_wiki_pipeline.py
python3 tests/test_edges_and_heavy_discovery.py
```
