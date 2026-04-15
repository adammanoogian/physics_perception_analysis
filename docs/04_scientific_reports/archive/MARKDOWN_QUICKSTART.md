# Markdown Report Quick Start Guide

This guide will help you get started writing scientific reports in Markdown and converting them to LaTeX for publication.

## Why Markdown?

- ✅ Easy to edit in VS Code without LaTeX compilation errors
- ✅ Live preview (Ctrl+Shift+V or Cmd+Shift+V)
- ✅ Focus on content, not formatting
- ✅ Convert to LaTeX when ready for publication

## Quick Start (5 Steps)

### Step 1: Start with the Template

Open `YOUR_CUSTOM_REPORT.md` in VS Code or copy it:

```bash
# Option 1: Edit the template directly
code docs/04_scientific_reports/YOUR_CUSTOM_REPORT.md

# Option 2: Make a copy for your specific report
cp docs/04_scientific_reports/YOUR_CUSTOM_REPORT.md docs/04_scientific_reports/my_analysis.md
code docs/04_scientific_reports/my_analysis.md
```

### Step 2: Write Your Report

Edit the Markdown file in VS Code:

1. **Fill in the header:**
   ```markdown
   # Physics Prediction and Psychotic-Like Experiences
   **Short Title:** Physics & PLE
   **Authors:** Your Name
   **Institution:** Your University
   ```

2. **Write your abstract:**
   Replace the placeholder with your 150-250 word abstract

3. **Write your interpretations:**
   Look for `[YOUR INTERPRETATION:...]` markers and replace them with your narrative

4. **Keep the placeholders:**
   Leave `%%STAT:...%%` and `%%FIG:...%%` as-is for now

5. **Preview as you write:**
   Press Ctrl+Shift+V (Windows/Linux) or Cmd+Shift+V (Mac) to see live preview

### Step 3: Fill with Statistics

Once your narrative is written, fill in the statistical values:

```bash
conda run -n ds_env python scripts/reporting/fill_markdown_report.py \
    docs/04_scientific_reports/my_analysis.md
```

This creates `my_analysis_filled.md` with all statistics and figures populated.

### Step 4: Review and Refine

Open the filled report:

```bash
code docs/04_scientific_reports/my_analysis_filled.md
```

Check for:
- ✓ `[STAT NOT FOUND]` markers - fix placeholder names if needed
- ✓ `[FIGURE NOT FOUND]` markers - check figure descriptions
- ✓ Statistical values look correct
- ✓ Figures appear in preview
- ✓ All interpretations are complete

### Step 5: Convert to LaTeX (When Ready)

When you're satisfied with the content:

```bash
conda run -n ds_env python scripts/reporting/markdown_to_latex.py \
    docs/04_scientific_reports/my_analysis_filled.md \
    --output docs/04_scientific_reports/my_analysis_final.tex
```

Then either:
- Upload `my_analysis_final.tex` to Overleaf
- Compile locally with pdflatex

## Common Tasks

### Preview Your Markdown

1. Open the .md file in VS Code
2. Press `Ctrl+Shift+V` (Windows/Linux) or `Cmd+Shift+V` (Mac)
3. Edit and save - preview updates automatically

### Check Available Statistics

Look at the appendix in `YOUR_CUSTOM_REPORT.md` or check:

```bash
# View all available macros
cat data/human_v5/analysis_outputs/report_inputs/latex_macros.tex | grep "\\newcommand"
```

Common placeholders:
- `%%STAT:Nparticipants%%` - Sample size
- `%%STAT:Ntrials%%` - Total trials
- `%%STAT:HQegressConfidenceT%%` - t-statistic for HQ confidence comparison
- `%%STAT:egressDirectionalErrorANOVAF%%` - F-statistic for egress ANOVA

### Check Available Figures

```bash
# View figure inventory
cat data/human_v5/analysis_outputs/figures_metadata/figure_inventory.csv
```

Common figure descriptions:
- `%%FIG:scale_distributions%%`
- `%%FIG:cluster_radar_plot%%`
- `%%FIG:hq_confidence_comparison%%`

### Update Statistics After New Analyses

If you've run new analyses:

```bash
# 1. Regenerate LaTeX macros
conda run -n ds_env python scripts/reporting/generate_latex_macros.py

# 2. Re-fill your report
conda run -n ds_env python scripts/reporting/fill_markdown_report.py \
    docs/04_scientific_reports/my_analysis.md
```

## Markdown Formatting Reference

### Headings
```markdown
# Main Title (LaTeX \section)
## Section (LaTeX \subsection)
### Subsection (LaTeX \subsubsection)
```

### Emphasis
```markdown
*italics*
**bold**
```

### Lists
```markdown
- Item 1
- Item 2
  - Sub-item 2.1
```

### Tables
```markdown
| Header 1 | Header 2 |
|----------|----------|
| Data 1   | Data 2   |
```

### Inline Code/Math
```markdown
Use LaTeX syntax for math: $M = 4.5$, $SD = 1.2$
Or italics for statistics: *M* = 4.5, *SD* = 1.2
```

### Citations (for conversion)
```markdown
Previous research (Smith, 2020) found...
```

## Troubleshooting

### Statistics Not Found

**Problem:** `[STAT NOT FOUND: SomeValue]` appears in filled report

**Solutions:**
1. Check the placeholder name spelling
2. View available macros: `cat data/human_v5/analysis_outputs/report_inputs/latex_macros.tex`
3. Regenerate macros: `python scripts/reporting/generate_latex_macros.py`

### Figure Not Found

**Problem:** `[FIGURE NOT FOUND: description]` appears

**Solutions:**
1. Check `data/human_v5/analysis_outputs/figures_metadata/figure_inventory.csv`
2. Use more specific or more general keywords
3. Manually insert figure path: `![caption](../../figures/v5/path/to/figure.png)`

### Conversion Issues

**Problem:** Markdown → LaTeX conversion doesn't look right

**Solutions:**
1. Review the converted .tex file
2. Manually adjust complex tables or figures
3. Check for special characters that need escaping

## Example Workflow

Here's a complete example from start to finish:

```bash
# 1. Copy template
cp docs/04_scientific_reports/YOUR_CUSTOM_REPORT.md \
   docs/04_scientific_reports/confidence_analysis.md

# 2. Edit in VS Code (write your narrative)
code docs/04_scientific_reports/confidence_analysis.md

# 3. Fill with statistics
conda run -n ds_env python scripts/reporting/fill_markdown_report.py \
    docs/04_scientific_reports/confidence_analysis.md

# 4. Review filled version
code docs/04_scientific_reports/confidence_analysis_filled.md

# 5. Convert to LaTeX
conda run -n ds_env python scripts/reporting/markdown_to_latex.py \
    docs/04_scientific_reports/confidence_analysis_filled.md \
    --output docs/04_scientific_reports/confidence_analysis_final.tex

# 6. Upload to Overleaf or compile locally
cd docs/04_scientific_reports/
pdflatex confidence_analysis_final.tex
bibtex confidence_analysis_final
pdflatex confidence_analysis_final.tex
pdflatex confidence_analysis_final.tex
```

## Tips for Success

1. **Write first, fill later:** Focus on your narrative and interpretations before filling statistics
2. **Use preview:** Keep VS Code preview open while writing (Ctrl+Shift+V)
3. **Version control:** Commit your .md template, not the filled version
4. **Check stats regularly:** Make sure placeholders match available macros
5. **Iterate:** You can re-fill the report multiple times as your narrative evolves
6. **Convert once ready:** Only convert to LaTeX when your content is finalized

## Next Steps

- Open `YOUR_CUSTOM_REPORT.md` and start writing
- Check `REPORTING_WORKFLOW.md` for detailed documentation
- View `STATS_QUICK_REFERENCE.md` for available statistical placeholders
- See example filled report (when available)

Happy writing!
