param(
    [int]$Gpu = 0,
    [string[]]$Seeds = @("1234"),
    [int]$Epochs = 50,
    [int]$BatchSize = 128,
    [double]$Lr = 1e-4,
    [string]$DataDir = "Dataset/Crowdsource",
    [string]$Problem = "Crowdsource",
    [string]$PythonExe = "E:\anaconda3\envs\eeg2rep\python.exe"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logRoot = Join-Path $root ("Results\ablation_logs\crowdsource_spectral_50ep_" + $timestamp)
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

# Accept both styles:
# -Seeds 1234 2024 3407
# -Seeds 1234,2024,3407
$normalizedSeeds = @()
foreach ($s in $Seeds) {
    if ($null -eq $s) { continue }
    $parts = $s.ToString().Split(",", [System.StringSplitOptions]::RemoveEmptyEntries)
    foreach ($p in $parts) {
        $seedText = $p.Trim()
        if ($seedText.Length -gt 0) {
            $normalizedSeeds += $seedText
        }
    }
}
if ($normalizedSeeds.Count -eq 0) {
    throw "No valid seeds provided."
}

$baseArgs = @(
    "--Training_mode", "Rep-Learning",
    "--problem", $Problem,
    "--data_dir", $DataDir,
    "--epochs", $Epochs,
    "--batch_size", $BatchSize,
    "--lr", $Lr,
    "--gpu", $Gpu,
    "--eeg2rep_method", "enhanced",
    "--use_samg", "1",
    "--use_temporal", "0",
    "--use_vicreg", "0",
    "--use_orthogonal", "0",
    "--use_content", "0",
    "--mask_strategy", "topk",
    "--mask_ratio", "0.4",
    "--samg_entropy_weight", "0.0",
    "--samg_spectral_fusion", "gated",
    "--samg_spectral_scale", "1.0",
    "--samg_spectral_align_weight", "0.05",
    "--classifier_mode", "full_spectral",
    "--hard_negative_k", "0",
    "--key_metric", "accuracy"
)

$configs = @(
    @{
        Name = "00_spectral_none"
        Spectral = "none"
    },
    @{
        Name = "01_spectral_band"
        Spectral = "band"
    },
    @{
        Name = "02_spectral_afta"
        Spectral = "afta"
    }
)

$summary = @()

foreach ($seed in $normalizedSeeds) {
    foreach ($cfg in $configs) {
        $runName = ("seed_" + $seed + "__" + $cfg.Name)
        $logPath = Join-Path $logRoot ($runName + ".log")
        $errPath = Join-Path $logRoot ($runName + ".err.log")
        $args = @("main.py") + $baseArgs + @(
            "--seed", $seed,
            "--spectral_module", $cfg.Spectral
        )

        Write-Host "=================================================="
        Write-Host "Running: $runName"
        Write-Host "Spectral module: $($cfg.Spectral)"
        Write-Host "Log: $logPath"
        Write-Host "=================================================="

        $proc = Start-Process -FilePath $PythonExe `
            -ArgumentList $args `
            -NoNewWindow `
            -Wait `
            -PassThru `
            -RedirectStandardOutput $logPath `
            -RedirectStandardError $errPath

        $bestAcc = ""
        if (Test-Path $logPath) {
            $accLine = Select-String -Path $logPath -Pattern "线性探测最佳测试准确率:\s*([0-9.]+)" | Select-Object -Last 1
            if ($null -ne $accLine -and $accLine.Matches.Count -gt 0) {
                $bestAcc = $accLine.Matches[0].Groups[1].Value
            }
        }

        $summary += [PSCustomObject]@{
            run_name = $runName
            seed = $seed
            spectral_module = $cfg.Spectral
            best_acc = $bestAcc
            exit_code = $proc.ExitCode
            stdout_log = $logPath
            stderr_log = $errPath
        }
    }
}

$summaryPath = Join-Path $logRoot "run_summary.csv"
$summary | Export-Csv -Path $summaryPath -NoTypeInformation -Encoding UTF8

Write-Host ""
Write-Host "All runs finished."
Write-Host "Summary: $summaryPath"
Write-Host "Log dir: $logRoot"
