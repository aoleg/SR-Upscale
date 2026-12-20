@echo off
rem Builds srupscale-cli.exe and srupengine.dll. Usage: build.cmd [release|dev|package]
rem Finds Visual Studio (or its Build Tools) with vswhere, puts its bundled CMake and Ninja
rem on PATH, loads the x64 MSVC environment and runs the CMake preset. release also fills
rem the RELEASE folder; package does that and then makes the release archive from it.
setlocal
set "PRESET=%~1"
if "%PRESET%"=="" set "PRESET=release"
set "TARGET="
if /i "%PRESET%"=="package" (
  set "PRESET=release"
  set "TARGET=--target package_release"
)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo vswhere.exe not found. Install Visual Studio 2022 or newer, or its Build Tools, with the C++ workload.
  exit /b 1
)
set "VSDIR="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -products * -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if "%VSDIR%"=="" (
  echo No Visual Studio installation with the MSVC x64 tools was found.
  exit /b 1
)
set "CMDIR=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "PATH=%CMDIR%\CMake\bin;%CMDIR%\Ninja;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
  echo vcvars64.bat failed.
  exit /b 1
)
if not exist "%~dp0third_party\cutlass\include\cutlass\cutlass.h" (
  git -C "%~dp0." submodule update --init third_party/cutlass third_party/flash-attention third_party/comfy-kitchen || exit /b 1
)
if not exist "%~dp0third_party\libwebp\src\webp\encode.h" (
  git -C "%~dp0." submodule update --init third_party/libwebp || exit /b 1
)
if not exist "%~dp0build\ffmpeg\include\libavcodec\avcodec.h" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0cmake\fetch-ffmpeg.ps1" || exit /b 1
)
pushd "%~dp0"
cmake --preset %PRESET% || (popd & exit /b 1)
cmake --build --preset %PRESET% || (popd & exit /b 1)
if defined TARGET cmake --build --preset %PRESET% %TARGET% || (popd & exit /b 1)
popd
if /i "%PRESET%"=="release" (echo Built RELEASE\srupscale-cli.exe) else (echo Built build\%PRESET%\bin\srupscale-cli.exe)
