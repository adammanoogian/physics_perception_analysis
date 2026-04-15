@echo off
REM =============================================================================
REM DDM Fitting Script for Local Windows Execution
REM =============================================================================
REM
REM Usage:
REM   run_ddm_local.bat                          # Default: egress only, 3 models
REM   run_ddm_local.bat --all-egress             # All egress conditions
REM   run_ddm_local.bat --models all             # All 7 models
REM
REM Estimated runtime:
REM   - 3 models, egress only: ~30-60 min
REM   - 7 models, all egress: ~2-4 hours (single CPU)
REM =============================================================================

echo ==============================================
echo DDM Fitting - Local Execution
echo ==============================================
echo Start time: %date% %time%
echo.

REM Set Python path (adjust as needed)
set PYTHON=C:\Users\aman0087\AppData\Local\miniforge3\envs\ds_env\python.exe

REM Navigate to project root
cd /d "%~dp0..\.."

REM Default parameters
set SUBCONDITIONS=egress
set MODELS=null,phase,phase_hq
set N_CPUS=1

REM Parse arguments
if "%1"=="--all-egress" (
    set SUBCONDITIONS=egress,egress+temporal,egress+overlap
)
if "%2"=="all" (
    set MODELS=null,phase,phase_hq,phase_hq_urgency,hq_bias,hq_phases,full
)

echo Configuration:
echo   Subconditions: %SUBCONDITIONS%
echo   Models: %MODELS%
echo   CPUs: %N_CPUS%
echo.

REM Run analysis
%PYTHON% scripts\analysis\09_pyddm_analysis.py --subconditions %SUBCONDITIONS% --models %MODELS% --n-cpus %N_CPUS%

echo.
echo ==============================================
echo Completed at: %date% %time%
echo ==============================================
pause
