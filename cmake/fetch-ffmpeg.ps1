# Fetches the FFmpeg that the video module is built against while it is being developed: one pinned prebuilt LGPL
# shared package for Windows x64 (headers, import libraries, DLLs), checked against its SHA-256 and unpacked into a
# build-local folder that git ignores. No FFmpeg binary is committed, and no GPL or nonfree build is accepted: the
# script reads the configure line embedded in avcodec's DLL and refuses the package if it shows --enable-gpl or
# --enable-nonfree, or if an encoder, decoder or filter the module needs is missing. Nothing in the package is run.
#
# The package is BtbN/FFmpeg-Builds' month-end build of 2026-11-30 (month-end builds are kept; daily ones are pruned),
# FFmpeg's release/8.1 branch at commit 945159fc5ba05803b630b64bfe62ace6d50b85ad (22 commits before the n8.1.4 tag),
# variant win64-lgpl-shared-8.1. Matching source: https://github.com/FFmpeg/FFmpeg/tree/945159fc5ba05803b630b64bfe62ace6d50b85ad
# and, for the libraries the package links in statically and the configure line, the build scripts at
# https://github.com/BtbN/FFmpeg-Builds/tree/autobuild-2026-11-30-12-45 . Release 0.3.0 ships this package
# (THIRD_PARTY_NOTICES.md names it); an FFmpeg built from source for SR Upscale alone is planned (plan V1b).
#
# Usage: fetch-ffmpeg.ps1 [-Destination <folder>]   (default: build\ffmpeg beside this script's parent folder)
# Afterwards <folder>\include, <folder>\lib (import libraries, *.lib) and <folder>\bin (the DLLs only) exist, and
# <folder>\PACKAGE.txt records where they came from. CMake finds the folder as SRUP_FFMPEG_DIR (cmake/ffmpeg.cmake).
param(
    [string] $Destination = (Join-Path (Split-Path -Parent $PSScriptRoot) 'build\ffmpeg'),
    [string] $Url = 'https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-shared-8.1.zip',
    [string] $Sha256 = 'ee25bbe9f737686b2184ff119cada3f3db3371e73d9a5839c63feaee84537d4e'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # Invoke-WebRequest is many times slower with the progress bar

$stamp = Join-Path $Destination 'PACKAGE.txt'
if ((Test-Path $stamp) -and ((Get-Content -Raw $stamp) -match [regex]::Escape($Sha256))) {
    Write-Host "FFmpeg is already in $Destination"
    exit 0
}

# Downloaded into a folder of its own, outside the destination, and unpacked there; only the three folders the build
# needs are copied out.
$work = Join-Path ([IO.Path]::GetTempPath()) "srup-ffmpeg-$($Sha256.Substring(0, 12))"
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Force -Path $work | Out-Null
$zip = Join-Path $work 'package.zip'
Write-Host "Downloading $Url"
Invoke-WebRequest -Uri $Url -OutFile $zip
$got = (Get-FileHash -Algorithm SHA256 $zip).Hash
if ($got -ne $Sha256.ToUpperInvariant()) { throw "$Url has SHA-256 $got, expected $Sha256" }

$unpack = Join-Path $work 'unpacked'
Expand-Archive -Path $zip -DestinationPath $unpack
$top = Get-ChildItem -Directory $unpack | Select-Object -First 1
foreach ($d in 'bin', 'include', 'lib') {
    if (-not (Test-Path (Join-Path $top.FullName $d))) { throw "the package has no $d folder" }
}

# The configure line is a string inside avcodec's DLL (avcodec_configuration()); read it without running anything.
$avcodec = Get-ChildItem (Join-Path $top.FullName 'bin') -Filter 'avcodec-*.dll' | Select-Object -First 1
if (-not $avcodec) { throw 'the package has no avcodec DLL' }
$text = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($avcodec.FullName))
$m = [regex]::Match($text, '--prefix=[\x20-\x7e]+')
if (-not $m.Success) { throw 'no configure line found in the avcodec DLL' }
$configure = $m.Value
foreach ($bad in '--enable-gpl', '--enable-nonfree') {
    if ($configure -match "$([regex]::Escape($bad))(\s|$)") { throw "the package was configured with $bad" }
}
# --enable-version3 is allowed (it makes the build LGPL 3 instead of 2.1, still LGPL); it is reported so that the
# notices can name the right version.
$lgpl = if ($configure -match '--enable-version3(\s|$)') { 'LGPL-3.0-or-later' } else { 'LGPL-2.1-or-later' }
# The encoders and the filter the module uses, by the names libavcodec and libavfilter register them under.
$avfilter = Get-ChildItem (Join-Path $top.FullName 'bin') -Filter 'avfilter-*.dll' | Select-Object -First 1
$filterText = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($avfilter.FullName))
foreach ($name in 'h264_nvenc', 'hevc_nvenc', 'h264_mf') {
    if ($text.IndexOf([char]0 + $name + [char]0) -lt 0) { throw "the package has no $name encoder" }
}
if ($filterText.IndexOf([char]0 + 'bwdif' + [char]0) -lt 0) { throw 'the package has no bwdif filter' }

if (Test-Path $Destination) { Remove-Item -Recurse -Force $Destination }
New-Item -ItemType Directory -Force -Path $Destination | Out-Null
foreach ($d in 'include', 'lib') {
    Copy-Item -Recurse -Path (Join-Path $top.FullName $d) -Destination $Destination
}
# Only the libraries: the package's programs (ffmpeg, ffprobe, ffplay) are neither needed nor run
New-Item -ItemType Directory -Force -Path (Join-Path $Destination 'bin') | Out-Null
Copy-Item -Path (Join-Path $top.FullName 'bin\*.dll') -Destination (Join-Path $Destination 'bin')
# Licence text of the package, kept beside it
Get-ChildItem -File $top.FullName | Where-Object { $_.Name -match 'LICENSE|COPYING' } | Copy-Item -Destination $Destination
$dlls = (Get-ChildItem (Join-Path $Destination 'bin') -Filter '*.dll' -Name | Sort-Object) -join ' '
@"
url: $Url
sha256: $Sha256
package folder: $($top.Name)
source: https://github.com/FFmpeg/FFmpeg/tree/945159fc5ba05803b630b64bfe62ace6d50b85ad
build scripts: https://github.com/BtbN/FFmpeg-Builds/tree/autobuild-2026-11-30-12-45
licence: $lgpl
dlls: $dlls
configure: $configure
"@ | Set-Content -Encoding UTF8 $stamp
Remove-Item -Recurse -Force $work
Write-Host "FFmpeg unpacked into $Destination ($lgpl)"
Write-Host "configure: $configure"
