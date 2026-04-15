@echo off
setlocal

if not exist "build\\intermediate" (
  mkdir "build\\intermediate" >nul
)

REM Ensure `build\_output\manuscript.tex` is the arXiv-template output.
REM Quarto's pandoc step writes `manuscript.tex` to the project root; we
REM deliberately mirror it into the output-dir so downstream tooling doesn't
REM accidentally pick up a stale/non-template `build\_output\manuscript.tex`.
if exist "build\\_output" (
  if exist "manuscript.tex" (
    copy /Y "manuscript.tex" "build\\_output\\manuscript.tex" >nul
  )
)

REM Keep `manuscript.tex` and `manuscript_files/` in the manuscript root so the
REM entire `manuscript/` folder can be uploaded to Overleaf as-is (single-folder
REM workflow). We still copy a snapshot of intermediates into build\intermediate
REM for tidiness/debugging.
if exist "manuscript.tex" (
  copy /Y "manuscript.tex" "build\\intermediate\\manuscript.tex" >nul
)

REM Copy a snapshot of manuscript_files into build\intermediate.
if exist "manuscript_files" (
  if exist "build\\intermediate\\manuscript_files" (
    rmdir /S /Q "build\\intermediate\\manuscript_files"
  )
  xcopy /E /I /Y "manuscript_files" "build\\intermediate\\manuscript_files" >nul
)

for %%F in (manuscript.quarto_ipynb_*) do (
  move /Y "%%F" "build\\intermediate\\" >nul
)

REM Some Quarto intermediates are emitted under `build\` when output-dir is set.
if exist "build\\manuscript.tex" (
  move /Y "build\\manuscript.tex" "build\\intermediate\\manuscript.tex" >nul
)

REM Same for builds emitted under build\ when output-dir is set.
if exist "build\\manuscript_files" (
  if exist "build\\intermediate\\manuscript_files" (
    rmdir /S /Q "build\\intermediate\\manuscript_files"
  )
  xcopy /E /I /Y "build\\manuscript_files" "build\\intermediate\\manuscript_files" >nul
)

for %%F in (build\\manuscript.quarto_ipynb_*) do (
  move /Y "%%F" "build\\intermediate\\" >nul
)

REM Keep staged arxiv.sty in root so Overleaf can compile `manuscript.tex`
REM directly after uploading the whole `manuscript/` folder.

endlocal

