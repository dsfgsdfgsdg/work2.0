param(
    [int]$Gpu = 0,
    [int]$Seed = 1234,
    [int]$Epochs = 30,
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
$logRoot = Join-Path $root ("Results\ablation_logs\crowdsource_samg_grid_" + $timestamp)
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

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
    "--gpu", $Gpu,
    "--eeg2rep_method", "enhanced",
    "--use_temporal", "1",
    "--use_vicreg", "1",
    "--use_orthogonal", "1",
    "--use_band", "1",
    "--use_content", "1"
)

$runs = @(
    @{
        Name = "00_no_samg_control"
        Args = @(
            "--use_samg", "0",
            "--mask_strategy", "topk"
        )
    },
    @{
        Name = "01_samg_topk_r04_e000"
        Args = @(
            "--use_samg", "1",
            "--mask_strategy", "topk",
            "--mask_ratio", "0.4",
            "--samg_entropy_weight", "0.00"
        )
    },
    @{
        Name = "02_samg_topk_r05_e001"
        Args = @(
            "--use_samg", "1",
            "--mask_strategy", "topk",
            "--mask_ratio", "0.5",
            "--samg_entropy_weight", "0.01"
        )
    },
    @{
        Name = "03_samg_topk_r06_e005"
        Args = @(
            "--use_samg", "1",
            "--mask_strategy", "topk",
            "--mask_ratio", "0.6",
            "--samg_entropy_weight", "0.05"
        )
    },
    @{
        Name = "04_samg_threshold_r05_e001"
        Args = @(
            "--use_samg", "1",
            "--mask_strategy", "threshold",
            "--mask_ratio", "0.5",
            "--samg_entropy_weight", "0.01"
        )
    },
    @{
        Name = "05_samg_threshold_r06_e005"
        Args = @(
            "--use_samg", "1",
            "--mask_strategy", "threshold",
            "--mask_ratio", "0.6",
            "--samg_entropy_weight", "0.05"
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
