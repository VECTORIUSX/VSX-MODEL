@echo off
setlocal enabledelayedexpansion
set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
if not exist "%VCVARS%" (
    echo vcvars64.bat not found. Edit build.bat to point at your VS install.
    exit /b 1
)
call "%VCVARS%" >nul
set VSX_SRC=
for %%f in (src\*.cpp) do (
    if not "%%~nxf"=="main.cpp" set "VSX_SRC=!VSX_SRC! %%f"
)
echo Building vsx.exe ...
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 src\*.cpp /Fe:vsx.exe ws2_32.lib || exit /b 1
echo Building vsx_tests.exe ...
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 !VSX_SRC! tests\main.cpp tests\run_tests.cpp /Fe:vsx_tests.exe ws2_32.lib || exit /b 1
echo Done.
endlocal
