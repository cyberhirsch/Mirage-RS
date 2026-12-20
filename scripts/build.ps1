# Configures and builds the core; the post-build step copies the DLL and PTX into addon/mirage/lib.
param(
    [string]$Config = "Release",
    [string]$OptiX = "$PSScriptRoot\..\external\optix-dev",
    [string]$Cuda = [Environment]::GetEnvironmentVariable("CUDA_PATH", "Machine"),
    [int]$Jobs = 8
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..").Path
$build = Join-Path $root "build"
if (-not $Cuda -or -not (Test-Path "$Cuda\bin\nvcc.exe")) { throw "CUDA Toolkit not found; pass -Cuda <path>" }

# Name the toolkit explicitly: shells opened before the CUDA install lack CUDA_PATH_V*, which MSBuild needs.
cmake -S $root -B $build -G "Visual Studio 17 2022" -A x64 -T "cuda=$Cuda" "-DOPTIX_ROOT=$OptiX"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --build $build --config $Config --parallel $Jobs
exit $LASTEXITCODE
