# SaC — Search as Code

Monorepo for the **Search as Code (SaC)** research project, unifying the execution harness, sandboxed parallel evaluation framework, and data synthesis pipeline.

## Repository Layout

```text
sac/
├── sac-harness/       # Minimal Search as Code Python harness (shell tool, Serper search, Reader/HTTP fetch, view_image, SQLite accounting)
├── evaluation/        # Lightweight parallel sandboxed evaluation framework (Docker / Linux unshare / local backends, multi-benchmark loader, LLM judge)
├── sac-sft/           # Guided expert demonstrations collected with the SaC harness
└── sac-synthesis/     # Graph & set-mining data synthesis pipeline
```

For expert trajectory collection and SFT export, see [sac-sft](sac-sft/README.md).

## Quick Start

### 1. Harness (`sac-harness/`)
- Provides the `shell(command, timeout_s)` tool contract, `search`/`fetch`/`search_image`/`reverse_image` (with `.many()` concurrency), `view_image()` visual observation channel, and multimodal turn-0 prompt support in `Agent.run()`.
- See [`sac-harness/sac-harness/README.md`](sac-harness/sac-harness/README.md) for usage and tests:
  ```bash
  cd sac-harness/sac-harness
  python3 -W error::ResourceWarning -m unittest discover -s tests -v
  ```

### 2. Evaluation (`evaluation/`)
- Zero-dependency parallel sandboxed evaluation supporting `docker`, rootless Linux `unshare`, and `local` backends, OpenSearch-VL unified Parquet datasets (with embedded images), pure-text benchmarks (`WideSearch`, `DeepSearchQA`), strict resume guards, and concurrent LLM-as-a-Judge.
- See [`evaluation/README.md`](evaluation/README.md) for details:
  ```bash
  cd evaluation
  python3 -W error::ResourceWarning -m unittest discover -s tests -v
  ```

### 3. Data Synthesis (`sac-synthesis/`)
- Set mining, Wikipedia resolution, and heavy-edge discovery pipeline.
- See [`sac-synthesis/README.md`](sac-synthesis/README.md) for details.
