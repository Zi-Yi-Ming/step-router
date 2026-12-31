@echo off
setlocal
set "SR_SCRIPT=%~dp0sr.py"
if not exist "%SR_SCRIPT%" (
  echo sr: launcher script not found: "%SR_SCRIPT%" 1>&2
  exit /b 1
)
if defined STEP_ROUTER_PYTHON goto :use_env
py -3.12 --version >nul 2>nul
if errorlevel 1 goto :use_python
py -3.12 "%SR_SCRIPT%" %*
exit /b %ERRORLEVEL%
:use_env
set "SR_PY=%STEP_ROUTER_PYTHON:"=%"
if not exist "%SR_PY%" (
  echo sr: STEP_ROUTER_PYTHON not found: "%SR_PY%" 1>&2
  exit /b 1
)
"%SR_PY%" "%SR_SCRIPT%" %*
exit /b %ERRORLEVEL%
:use_python
where python >nul 2>nul
if errorlevel 1 (
  echo sr: Python 3.12 was not found; install Python or set STEP_ROUTER_PYTHON. 1>&2
  exit /b 1
)
python "%SR_SCRIPT%" %*
exit /b %ERRORLEVEL%
