# Phase 3: Documentation - Context

**Gathered:** 2026-02-09
**Status:** Ready for planning

<domain>
## Phase Boundary

Create public-facing documentation that lets other researchers reproduce all paper figures and understand the analysis pipeline. Consolidate existing docs into a clean, minimal set. Release preparation (clean branch, .gitignore) is Phase 4.

</domain>

<decisions>
## Implementation Decisions

### README scope & audience
- Primary audience: other researchers who want to reuse or adapt the analysis pipeline
- Self-contained overview: enough to understand study design, conditions, and what analyses do without reading the paper
- Numbered list of pipeline stages (not a flowchart/diagram)
- CLAUDE.md excluded from public release entirely (handled in Phase 4 .gitignore)

### Reproduction instructions
- Provide both requirements.txt and conda environment.yml for environment setup
- Success verification: pipeline exits code 0 on success, no sample output verification needed
- No special runtime warnings for Bayesian analyses
- Document both full pipeline command AND individual script execution with CLI flags

### Doc consolidation
- **Final public doc set (3 files):**
  1. `README.md` — top-level, self-contained project overview + reproduction quick-start
  2. `docs/pipeline_guide.md` — merged from SCRIPT_CLI_REFERENCE.md + FIGURE_OUTPUT_MAPPING.md + DATA_PIPELINE_ARCHITECTURE.md
  3. `docs/methods_reference.md` — merged from DATA_ORGANIZATION_REFERENCE.md + SCALE_SCORING_REFERENCE.md + metric_interpretation.md
- `docs/legacy/` — keep in repo but exclude from public release (Phase 4)
- `docs/00_current_todos/`, `docs/01_project_protocol/` — remove from public, internal dev artifacts
- `V5_SCIENTIFIC_METHODS_RESULTS.md` — keep as standalone but gitignore from public release
- `docs/04_scientific_reports/` — exclude from public release

### Output documentation
- FIGURE_OUTPUT_MAPPING.md content is sufficient — merged into pipeline_guide.md
- No figure gallery or data dictionary needed
- CLI reference merged into pipeline_guide.md

### Claude's Discretion
- Exact section ordering within README
- How to handle the PAPER_FIGURES.md content (merge or drop)
- Level of detail in environment.yml
- Whether to generate requirements.txt from conda env or maintain separately
- BIAS_VARIANCE_DECOMPOSITION.md placement (likely exclude from public)

</decisions>

<specifics>
## Specific Ideas

- README should be self-contained enough that a researcher unfamiliar with the paper can understand the study and run analyses
- Pipeline guide is the "how to run everything" doc — single merged file covering architecture, CLI flags, and output mapping
- Methods reference is the "what does the data mean" doc — single merged file covering data organization, scales, and metrics

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope. Release preparation (.gitignore, clean branch, OSF hosting) belongs in Phase 4.

</deferred>

---

*Phase: 03-documentation*
*Context gathered: 2026-02-09*
