# Installs the parts of the CUDA Toolkit that the engine build needs (nvcc, its front end and NVVM back end, the
# CUDA runtime, the CCCL headers and cuRAND, whose curand_kernel.h CUTLASS's memory-efficient attention example
# includes) from NVIDIA's redistributable archives, into one folder laid out like a toolkit installation. No installer,
# no administrator rights and no Visual Studio integration: CMake with the Ninja generator needs only nvcc and the
# headers and libraries beside it. Only headers and static libraries are used; no CUDA DLL goes into the release.
#
# The archive list (redistrib_<version>.json) is checked against a pinned SHA-256, and every archive against the
# SHA-256 that the list gives for it, so the toolkit is exactly the pinned release.
#
# Usage: install-cuda.ps1 -Version 13.5.1 -ManifestSha256 <sha256> -Destination <folder>
# Afterwards <folder>\bin\nvcc.exe is the compiler; the build is pointed at it with CUDA_PATH and CUDACXX.
param(
    [Parameter(Mandatory)] [string] $Version,
    [Parameter(Mandatory)] [string] $ManifestSha256,
    [Parameter(Mandatory)] [string] $Destination,
    [string[]] $Components = @('cuda_nvcc', 'cuda_crt', 'libnvvm', 'cuda_cudart', 'cccl', 'libcurand')
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # Invoke-WebRequest is many times slower with the progress bar
$base = 'https://developer.download.nvidia.com/compute/cuda/redist'

if (Test-Path (Join-Path $Destination 'bin\nvcc.exe')) {
    Write-Host "CUDA $Version is already in $Destination"
    exit 0
}
$work = Join-Path ([IO.Path]::GetTempPath()) "cuda-redist-$Version"
New-Item -ItemType Directory -Force -Path $work | Out-Null

$manifestFile = Join-Path $work "redistrib_$Version.json"
Invoke-WebRequest -Uri "$base/redistrib_$Version.json" -OutFile $manifestFile
$got = (Get-FileHash -Algorithm SHA256 $manifestFile).Hash
if ($got -ne $ManifestSha256.ToUpperInvariant()) {
    throw "redistrib_$Version.json has SHA-256 $got, expected $ManifestSha256"
}
$manifest = Get-Content -Raw $manifestFile | ConvertFrom-Json

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
foreach ($name in $Components) {
    $entry = $manifest.$name
    if (-not $entry) { throw "$name is not in redistrib_$Version.json" }
    $win = $entry.'windows-x86_64'
    if (-not $win) { throw "$name has no windows-x86_64 archive" }
    $zip = Join-Path $work (Split-Path -Leaf $win.relative_path)
    Write-Host "$name $($entry.version): $($win.relative_path) ($($win.size) bytes)"
    Invoke-WebRequest -Uri "$base/$($win.relative_path)" -OutFile $zip
    $hash = (Get-FileHash -Algorithm SHA256 $zip).Hash
    if ($hash -ne $win.sha256.ToUpperInvariant()) { throw "$zip has SHA-256 $hash, expected $($win.sha256)" }
    # Each archive holds one top folder (<name>-windows-x86_64-<version>-archive) with bin\, include\, lib\ and so
    # on; their contents are merged into the destination.
    $unpack = Join-Path $work $name
    if (Test-Path $unpack) { Remove-Item -Recurse -Force $unpack }
    Expand-Archive -Path $zip -DestinationPath $unpack
    $top = Get-ChildItem -Directory $unpack | Select-Object -First 1
    Get-ChildItem -Force $top.FullName | Copy-Item -Destination $Destination -Recurse -Force
    Remove-Item -Recurse -Force $unpack, $zip
}
Remove-Item -Recurse -Force $work
& (Join-Path $Destination 'bin\nvcc.exe') --version
if ($LASTEXITCODE -ne 0) { throw 'nvcc does not run' }
