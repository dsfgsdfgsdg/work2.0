param(
    [int]$Gpu = 0,
    [int]$Seed = 1234,
    [int]$Epochs = 50,
    [int]$BatchSize = 128,
    [double]$Lr = 1e-4,
    [string]$DataDir = "Dataset/Crowdsource",
    [string]$Problem = "Crowdsource",
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logRoot = Join-Path $root ("Results\ablation_logs\crowdsource_50ep_" + $timestamp)
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

# Resolve python path explicitly to avoid using a wrong environment
if (-not [System.IO.Path]::IsPathRooted($PythonExe)) {
    $cmd = Get-Command $PythonExe -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        $PythonExe = $cmd.Source
    }
}
if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}
Write-Host "Using Python: $PythonExe"

$commonArgs = @(
    "--Training_mode", "Rep-Learning",
    "--problem", $Problem,
    "--data_dir", $DataDir,
    "--epochs", $Epochs,
    "--batch_size", $BatchSize,
    "--lr", $Lr,
    "--seed", $Seed,
    "--gpu", $Gpu
)

$runs = @(
    @{
        Name = "00_enhanced_all_on"
        Args = @(
            "--eeg2rep_method", "enhanced",
            "--use_samg", "1",
            "--use_temporal", "1",
            "--use_vicreg", "1",
            "--use_orthogonal", "1",
            "--use_band", "1",
            "--use_content", "1",
            "--mask_strategy", "topk"
        )
    },
    @{
        Name = "01_minus_samg"
        Args = @(
            "--eeg2rep_method", "enhanced",
            "--use_samg", "0",
            "--use_temporal", "1",
            "--use_vicreg", "1",
            "--use_orthogonal", "1",
            "--use_band", "1",
            "--use_content", "1",
            "--mask_strategy", "topk"
        )
    },
    @{
        Name = "02_minus_temporal"
        Args = @(
            "--eeg2rep_method", "enhanced",
            "--use_samg", "1",
            "--use_temporal", "0",
            "--use_vicreg", "1",
            "--use_orthogonal", "1",
            "--use_band", "1",
            "--use_content", "1",
            "--mask_strategy", "topk"
        )
    },
    @{
        Name = "03_minus_vicreg"
        Args = @(
            "--eeg2rep_method", "enhanced",
            "--use_samg", "1",
            "--use_temporal", "1",
            "--use_vicreg", "0",
            "--use_orthogonal", "1",
            "--use_band", "1",
            "--use_content", "1",
            "--mask_strategy", "topk"
        )
    },
    @{
        Name = "04_minus_orthogonal"
        Args = @(
            "--eeg2rep_method", "enhanced",
            "--use_samg", "1",
            "--use_temporal", "1",
            "--use_vicreg", "1",
            "--use_orthogonal", "0",
            "--use_band", "1",
            "--use_content", "1",
            "--mask_strategy", "topk"
        )
    },
    @{
        Name = "05_minus_band"
        Args = @(
            "--eeg2rep_method", "enhanced",
            "--use_samg", "1",
            "--use_temporal", "1",
            "--use_vicreg", "1",
            "--use_orthogonal", "1",
            "--use_band", "0",
            "--use_content", "1",
            "--mask_strategy", "topk"
        )
    },
    @{
        Name = "06_minus_content"
        Args = @(
            "--eeg2rep_method", "enhanced",
            "--use_samg", "1",
            "--use_temporal", "1",
            "--use_vicreg", "1",
            "--use_orthogonal", "1",
            "--use_band", "1",
            "--use_content", "0",
            "--mask_strategy", "topk"
        )
    },
    @{
        Name = "07_original_eeg2rep"
        Args = @(
            "--eeg2rep_method", "original"
        )
    }
)

$summary = @()

foreach ($run in $runs) {
    $runName = $run.Name
    $logPath = Join-Path $logRoot ($runName + ".log")
    $errPath = Join-Path $logRoot ($runName + ".err.log")
    $args = @("main.py") + $commonArgs + $run.Args

    Write-Host "=================================================="
    Write-Host "Running: $runName"
    Write-Host "Log: $logPath"
    Write-Host "=================================================="

    $proc = Start-Process -FilePath $PythonExe `
        -ArgumentList $args `
        -NoNewWindow `
        -Wait `
        -PassThru `
        -RedirectStandardOutput $logPath `
        -RedirectStandardError $errPath

    $summary += [PSCustomObject]@{
        run_name = $runName
        exit_code = $proc.ExitCode
        stdout_log = $logPath
        stderr_log = $errPath
    }
}

$summaryPath = Join-Path $logRoot "run_summary.csv"
$summary | Export-Csv -Path $summaryPath -NoTypeInformation -Encoding UTF8

Write-Host ""
Write-Host "All runs finished."
Write-Host "Summary: $summaryPath"
Write-Host "Log dir: $logRoot"
