@echo off
setlocal enabledelayedexpansion
set "VSX_SRC="

where cl >nul 2>nul
if %ERRORLEVEL%==0 goto :build

set "VSX_VSDIR="
set "VSX_VSWHERE=C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSX_VSWHERE%" for /f "delims=" %%i in ('"%VSX_VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "VSX_VSDIR=%%i"
if not defined VSX_VSDIR set "VSX_VSDIR=C:\Program Files\Microsoft Visual Studio\2022\Community"
set "VCVARS=%VSX_VSDIR%\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
    echo vcvars64.bat not found. Edit build.bat to point at your VS install.
    exit /b 1
)
call "%VCVARS%" >nul

:build
for %%f in (src\*.cpp) do (
    if not "%%~nxf"=="main.cpp" set "VSX_SRC=!VSX_SRC! %%f"
)
echo Building vsx.exe ...
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 src\*.cpp /Fe:vsx.exe ws2_32.lib || exit /b 1
echo Building vsx_tests.exe ...
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 !VSX_SRC! tests\main.cpp tests\run_tests.cpp /Fe:vsx_tests.exe ws2_32.lib || exit /b 1
echo Done.
endlocal
