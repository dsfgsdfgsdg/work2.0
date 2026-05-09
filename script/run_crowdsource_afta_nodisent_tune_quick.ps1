param(
    [int]$Gpu = 0,
    [string[]]$Seeds = @("1234"),
    [int]$Epochs = 100,
    [int]$BatchSize = 128,
    [double]$Lr = 1e-4,
    [string]$DataDir = "Dataset/Crowdsource",
    [string]$Problem = "Crowdsource",
    [string]$Suite = "quick",
    [string]$PythonExe = "E:\anaconda3\envs\eeg2rep\python.exe"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logRoot = Join-Path $root ("Results\ablation_logs\crowdsource_afta_nodisent_tune_${Epochs}ep_" + $timestamp)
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
    "--samg_entropy_weight", "0.0",
    "--hard_negative_k", "0",
    "--classifier_mode", "full_spectral",
    "--samg_spectral_fusion", "gated",
    "--key_metric", "accuracy",
    "--finetune_freeze_backbone", "0",
    "--finetune_lr", "1e-4",
    "--finetune_head_lr_mult", "1",
    "--finetune_weight_decay", "0"
)

$configs = @(
    @{
        Name = "01_ref_band"
        spectral_module = "band"
        mask_ratio = "0.40"
        samg_spectral_scale = "1.0"
        samg_spectral_align_weight = "0.05"
    },
    @{
        Name = "02_afta_base"
        spectral_module = "afta"
        mask_ratio = "0.40"
        samg_spectral_scale = "1.0"
        samg_spectral_align_weight = "0.05"
    },
    @{
        Name = "03_afta_align_001"
        spectral_module = "afta"
        mask_ratio = "0.40"
        samg_spectral_scale = "1.0"
        samg_spectral_align_weight = "0.01"
    },
    @{
        Name = "04_afta_align_000"
        spectral_module = "afta"
        mask_ratio = "0.40"
        samg_spectral_scale = "1.0"
        samg_spectral_align_weight = "0.0"
    },
    @{
        Name = "05_afta_scale_06_align_001"
        spectral_module = "afta"
        mask_ratio = "0.40"
        samg_spectral_scale = "0.6"
        samg_spectral_align_weight = "0.01"
    },
    @{
        Name = "06_afta_scale_14_align_001"
        spectral_module = "afta"
        mask_ratio = "0.40"
        samg_spectral_scale = "1.4"
        samg_spectral_align_weight = "0.01"
    },
    @{
        Name = "07_afta_mask_035_align_001"
        spectral_module = "afta"
        mask_ratio = "0.35"
        samg_spectral_scale = "1.0"
        samg_spectral_align_weight = "0.01"
    },
    @{
        Name = "08_afta_mask_050_align_001"
        spectral_module = "afta"
        mask_ratio = "0.50"
        samg_spectral_scale = "1.0"
        samg_spectral_align_weight = "0.01"
    }
)

if ($Suite -eq "quick") {
    $configs = $configs | Where-Object {
        $_.Name -in @(
            "01_ref_band",
            "02_afta_base",
            "03_afta_align_001",
            "05_afta_scale_06_align_001",
            "07_afta_mask_035_align_001"
        )
    }
}
elseif ($Suite -ne "full") {
    throw "Suite must be 'quick' or 'full'."
}

function Convert-ToArgList {
    param(
        [Parameter(Mandatory = $true)]
        [hashtable]$Map
    )

    $result = @()
    foreach ($key in $Map.Keys) {
        if ($key -eq "Name") { continue }
        $result += @("--$key", [string]$Map[$key])
    }
    return $result
}

function Parse-MetricsFromLog {
    param(
        [Parameter(Mandatory = $true)]
        [string]$LogPath
    )

    $lpAcc = ""
    $testAcc = ""
    $testF1 = ""
    $testAuroc = ""
    $testAuprc = ""

    if (-not (Test-Path $LogPath)) {
        return @{
            linear_probe_best = $lpAcc
            test_accuracy = $testAcc
            test_f1 = $testF1
            test_auroc = $testAuroc
            test_auprc = $testAuprc
        }
    }

    $lpLine = Select-String -Path $LogPath -Pattern "线性探测最佳测试准确率:\s*([0-9.]+)" | Select-Object -Last 1
    if ($null -ne $lpLine -and $lpLine.Matches.Count -gt 0) {
        $lpAcc = $lpLine.Matches[0].Groups[1].Value
    }

    $summaryLine = Select-String -Path $LogPath -Pattern "Best Model Test Summary:.*" | Select-Object -Last 1
    if ($null -ne $summaryLine) {
        $line = $summaryLine.Line

        $accMatch = [regex]::Match($line, "accuracy:\s*([0-9.]+)")
        if ($accMatch.Success) { $testAcc = $accMatch.Groups[1].Value }

        $f1Match = [regex]::Match($line, "f1:\s*([0-9.]+)")
        if ($f1Match.Success) { $testF1 = $f1Match.Groups[1].Value }

        $aurocMatch = [regex]::Match($line, "AUROC:\s*([0-9.]+)")
        if ($aurocMatch.Success) { $testAuroc = $aurocMatch.Groups[1].Value }

        $auprcMatch = [regex]::Match($line, "AUPRC:\s*([0-9.]+)")
        if ($auprcMatch.Success) { $testAuprc = $auprcMatch.Groups[1].Value }
    }

    return @{
        linear_probe_best = $lpAcc
        test_accuracy = $testAcc
        test_f1 = $testF1
        test_auroc = $testAuroc
        test_auprc = $testAuprc
    }
}

$summary = @()

foreach ($seed in $normalizedSeeds) {
    foreach ($cfg in $configs) {
        $runName = ("seed_" + $seed + "__" + $cfg.Name)
        $logPath = Join-Path $logRoot ($runName + ".log")
        $errPath = Join-Path $logRoot ($runName + ".err.log")
        $cfgArgs = Convert-ToArgList -Map $cfg
        $args = @("main.py") + $baseArgs + @("--seed", $seed) + $cfgArgs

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

        $metrics = Parse-MetricsFromLog -LogPath $logPath

        $summary += [PSCustomObject]@{
            run_name = $runName
            seed = $seed
            spectral_module = $cfg.spectral_module
            mask_ratio = $cfg.mask_ratio
            samg_spectral_scale = $cfg.samg_spectral_scale
            samg_spectral_align_weight = $cfg.samg_spectral_align_weight
            linear_probe_best = $metrics["linear_probe_best"]
            test_accuracy = $metrics["test_accuracy"]
            test_f1 = $metrics["test_f1"]
            test_auroc = $metrics["test_auroc"]
            test_auprc = $metrics["test_auprc"]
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
Write-Host "Suite: $Suite"
Write-Host "Summary: $summaryPath"
Write-Host "Log dir: $logRoot"
