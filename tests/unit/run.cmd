@echo off
rem Builds and runs the CPU unit tests (srup_unit_cpu) on their own, without the CUDA toolkit: finds Visual Studio
rem (or its Build Tools) with vswhere, puts its bundled CMake and Ninja on PATH, loads the x64 MSVC environment,
rem then configures, builds and runs tests\unit in build\unit. Exit code 0 when every test passes.
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo vswhere.exe not found. Install Visual Studio 2022 or newer, or its Build Tools, with the C++ workload.
  exit /b 1
)
set "VSDIR="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -products * -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 Microsoft.VisualStudio.Component.VC.CMake.Project -property installationPath`) do set "VSDIR=%%i"
if "%VSDIR%"=="" (
  echo No Visual Studio installation with the MSVC x64 tools and CMake was found.
  exit /b 1
)
set "CMDIR=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%CMDIR%\CMake\bin;%CMDIR%\Ninja;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
  echo vcvars64.bat failed.
  exit /b 1
)
set "ROOT=%~dp0..\.."
cmake -S "%~dp0." -B "%ROOT%\build\unit" -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
cmake --build "%ROOT%\build\unit" || exit /b 1
ctest --test-dir "%ROOT%\build\unit" --output-on-failure || exit /b 1
