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
$logRoot = Join-Path $root ("Results\ablation_logs\crowdsource_afta_orthogonal_50ep_" + $timestamp)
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
    "--use_content", "1",
    "--spectral_module", "afta",
    "--mask_strategy", "topk",
    "--mask_ratio", "0.4",
    "--samg_entropy_weight", "0.0"
)

$configs = @(
    @{
        Name = "00_afta_orthogonal_on"
        Orthogonal = "1"
    },
    @{
        Name = "01_afta_orthogonal_off"
        Orthogonal = "0"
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
            "--use_orthogonal", $cfg.Orthogonal
        )

        Write-Host "=================================================="
        Write-Host "Running: $runName"
        Write-Host "AFTA: on | Orthogonal: $($cfg.Orthogonal)"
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
        $bestMode = ""
        if (Test-Path $logPath) {
            $accLine = Select-String -Path $logPath -Pattern "线性探测最佳测试准确率:\s*([0-9.]+)" | Select-Object -Last 1
            if ($null -ne $accLine -and $accLine.Matches.Count -gt 0) {
                $bestAcc = $accLine.Matches[0].Groups[1].Value
            }
        }
        if (Test-Path $errPath) {
            $modeLine = Select-String -Path $errPath -Pattern "最佳线性探测模式:\s*(\S+)" | Select-Object -Last 1
            if ($null -ne $modeLine -and $modeLine.Matches.Count -gt 0) {
                $bestMode = $modeLine.Matches[0].Groups[1].Value
            }
        }

        $summary += [PSCustomObject]@{
            run_name = $runName
            seed = $seed
            spectral_module = "afta"
            use_orthogonal = $cfg.Orthogonal
            best_acc = $bestAcc
            best_probe_mode = $bestMode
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
