@echo off
setlocal enabledelayedexpansion

REM ============================================================
REM  tree.bat - Print directory tree, with exclusions + limits
REM  Fully excluded : .claude __pycache__ .venv .git node_modules
REM  Limited (max 2 files shown) : Twitter15 Twitter16
REM  Usage:  tree.bat            (uses current folder)
REM          tree.bat "C:\path"  (uses given folder)
REM          Output also saved to tree.txt
REM ============================================================

if "%~1"=="" (set "ROOT=%CD%") else (set "ROOT=%~1")

REM --- Folders to skip entirely (lowercase) ---
set "EXCLUDE=.claude __pycache__ .venv .git node_modules"

REM --- Folders where only the first few files are shown (lowercase) ---
set "LIMITED=twitter15 twitter16"

REM --- Max files to show inside a LIMITED folder ---
set "MAXFILES=2"

set "OUTFILE=tree.txt"

> "%OUTFILE%" echo %ROOT%
echo %ROOT%

call :walk "%ROOT%" ""

echo.
echo Tree saved to "%OUTFILE%"
endlocal
goto :eof


:walk
REM %~1 = current folder, %~2 = indentation prefix
set "CUR=%~1"
set "PREFIX=%~2"

REM ---- Is the CURRENT folder a limited one? ----
set "CURNAME=%~nx1"
set "ISLIMIT="
for %%L in (%LIMITED%) do (
    if /i "!CURNAME!"=="%%L" set "ISLIMIT=1"
)

REM ---- Print files in this folder ----
set /a COUNT=0
for %%F in ("%CUR%\*") do (
    set /a COUNT+=1
    if defined ISLIMIT (
        if !COUNT! LEQ %MAXFILES% (
            >> "%OUTFILE%" echo %PREFIX%^|-- %%~nxF
            echo %PREFIX%^|-- %%~nxF
        )
    ) else (
        >> "%OUTFILE%" echo %PREFIX%^|-- %%~nxF
        echo %PREFIX%^|-- %%~nxF
    )
)

REM ---- If limited and there were more files, note the truncation ----
if defined ISLIMIT (
    if !COUNT! GTR %MAXFILES% (
        set /a MORE=COUNT-%MAXFILES%
        >> "%OUTFILE%" echo %PREFIX%^|-- ... ^(!MORE! more files hidden^)
        echo %PREFIX%^|-- ... ^(!MORE! more files hidden^)
    )
)

REM ---- Recurse into subfolders (skipping excluded) ----
for /d %%D in ("%CUR%\*") do (
    set "NAME=%%~nxD"
    set "SKIP="
    for %%X in (%EXCLUDE%) do (
        if /i "!NAME!"=="%%X" set "SKIP=1"
    )
    if not defined SKIP (
        >> "%OUTFILE%" echo %PREFIX%^+-- [!NAME!]
        echo %PREFIX%^+-- [!NAME!]
        call :walk "%%~fD" "%PREFIX%    "
    )
)
goto :eof