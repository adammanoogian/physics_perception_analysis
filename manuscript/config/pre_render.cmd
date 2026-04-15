@echo off
setlocal

REM Ensure LaTeX can find arxiv.sty during render.
REM Canonical copy lives under reference\arxiv\arxiv.sty.
if exist "reference\\arxiv\\arxiv.sty" (
  copy /Y "reference\\arxiv\\arxiv.sty" "arxiv.sty" >nul
)

REM Pre-convert external SVG figures to PDF for LaTeX/PDF output.
REM Quarto's built-in SVG->PDF conversion requires rsvg-convert, which isn't
REM available on this machine. We use svglib+reportlab instead.
set PY39=C:\Users\aman0087\AppData\Local\Programs\Python\Python39\python.exe

if exist "%PY39%" (
  if not exist "build\\assets" (
    mkdir "build\\assets" >nul
  )

  "%PY39%" "config\\convert_svg_to_pdf.py" --svg "..\\figures\\v5\\by_subcondition\\egress_magnitude\\bayesian_glmm\\magnitude\\scale_overlay_halfeye_egress_magnitude.svg" --pdf "build\\assets\\scale_overlay_halfeye_egress_magnitude.pdf"
  "%PY39%" "config\\convert_svg_to_pdf.py" --svg "..\\figures\\v5\\by_subcondition\\temporal\\bayesian_glmm\\scale_overlay_halfeye_temporal.svg" --pdf "build\\assets\\scale_overlay_halfeye_temporal.pdf"
  "%PY39%" "config\\convert_svg_to_pdf.py" --svg "..\\figures\\v5\\by_subcondition\\overlap\\bayesian_glmm\\scale_overlay_halfeye_overlap.svg" --pdf "build\\assets\\scale_overlay_halfeye_overlap.pdf"
  "%PY39%" "config\\convert_svg_to_pdf.py" --svg "..\\figures\\v5\\by_subcondition\\mass+size\\bayesian_glmm\\scale_overlay_halfeye_mass_size.svg" --pdf "build\\assets\\scale_overlay_halfeye_mass_size.pdf"
)

endlocal

