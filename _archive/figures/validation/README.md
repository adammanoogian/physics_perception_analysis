# Figures Validation Queue

Figures in this folder are drafts under review before promotion to `figures/v5/`.

---

## Currently Validating

*No figures currently in validation*

---

## Naming Convention

All draft figures should use the prefix: `DRAFT_{description}.png`

Examples:
- `DRAFT_egress_boxplot.png`
- `DRAFT_hq_correlation_panel.png`
- `DRAFT_mass_size_interaction.png`

---

## Validation Checklist

Before promoting a figure:

- [ ] Axes properly labeled with units
- [ ] Title is clear and descriptive
- [ ] Legend is present and readable
- [ ] Font sizes appropriate for intended use
- [ ] Color scheme is colorblind-friendly
- [ ] Reference lines included where appropriate (e.g., endpoint lines for error metrics)
- [ ] Statistical annotations present if applicable
- [ ] DPI sufficient for publication (300+)

---

## Promotion Process

When a figure passes validation:

1. Remove `DRAFT_` prefix
2. Use descriptive final name
3. Move to appropriate subfolder in `figures/v5/`
4. Update any scripts that reference the figure
5. Commit with associated script changes

---

## Archive Process

If a figure is replaced or deprecated:

1. Move to `figures/archive/`
2. Add date to filename: `{YYYYMMDD}_{original_name}.png`
3. Document reason for archival
