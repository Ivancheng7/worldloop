<#
WorldLoop 补跑脚本（只补缺口，绝不覆盖已有 run）

用法
----
  cd C:\Users\27236\Desktop\vla
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_backfill.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_backfill.ps1 -ScoreOnly

后台启动（不阻塞当前窗口）
----
  Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','C:\Users\27236\Desktop\vla\scripts\run_backfill.ps1' -WindowStyle Hidden

做什么
----
  1. 备份现有 results\*\metrics.json 到 _tmp\<时间戳>-backfill-metrics-backup\
  2. yume 核心集缺口 6 条（small_empty_room_1/2 × 3 协议）
  3. wan OOD 15 条（cases_ood/cases.json 全量）
  4. wan 核心集缺口 13 条
  5. 全部跑完后 score（core 用 cases/cases.json，OOD 用 cases_ood/cases.json）
     再 report --out docs\RESULTS_leaderboard.md

日志
----
  results\backfill_yume.log
  results\backfill_wan_ood.log
  results\backfill_wan_core.log
  results\backfill_score.log      (score + report)

要点
----
  * 所有 run 命令都不带 --force：worldloop 对已有 meta.json 的 case 直接跳过，
    因此已有结果天然不会被覆盖（这是补跑语义，不是重跑语义）。
  * matrix_game_3_5 需要 HF PRO token，本脚本不涉及。
  * 单进程串行执行，避免两个模型同时抢 16G 显存。
#>

param(
    [switch]$ScoreOnly
)

$ErrorActionPreference = 'Continue'
$ProgressPreference    = 'SilentlyContinue'

$root = 'C:\Users\27236\Desktop\vla'
Set-Location $root

$resDir = Join-Path $root 'results'
if (-not (Test-Path $resDir)) { New-Item -ItemType Directory -Force -Path $resDir | Out-Null }

$pyEval = Join-Path $root '.venv\Scripts\python.exe'
$pyYume = Join-Path $root '.venv_yume\Scripts\python.exe'
$pyWan  = Join-Path $root '.venv_wan\Scripts\python.exe'
if (-not (Test-Path $pyEval)) { throw "missing interpreter: $pyEval" }
if (-not $ScoreOnly) {
    if (-not (Test-Path $pyYume)) { throw "missing interpreter: $pyYume" }
    if (-not (Test-Path $pyWan))  { throw "missing interpreter: $pyWan" }
}

$logYume    = Join-Path $resDir 'backfill_yume.log'
$logWanOod  = Join-Path $resDir 'backfill_wan_ood.log'
$logWanCore = Join-Path $resDir 'backfill_wan_core.log'
$logScore   = Join-Path $resDir 'backfill_score.log'

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$backupDir = Join-Path $root ('_tmp\' + $stamp + '-backfill-metrics-backup')
New-Item -ItemType Directory -Force -Path $backupDir | Out-Null
Get-ChildItem -Path $resDir -Filter metrics.json -Recurse -ErrorAction SilentlyContinue | ForEach-Object {
    $name = Split-Path (Split-Path $_.FullName -Parent) -Leaf
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $backupDir ($name + '_metrics.json')) -Force
}

function Write-Stamp {
    param([string]$msg, [string]$log)
    $line = '[{0:yyyy-MM-dd HH:mm:ss}] {1}' -f (Get-Date), $msg
    Write-Host $line
    if ($log) {
        $line | Out-File -LiteralPath $log -Append -Width 4096
    }
}

function Invoke-Py {
    [OutputType([int])]
    param([string]$exe, [string[]]$argv, [string]$log)
    Write-Stamp ('CMD: ' + $exe + ' ' + ($argv -join ' ')) $log
    $t0 = Get-Date
    & $exe @argv 2>&1 | Out-File -LiteralPath $log -Append -Width 4096
    $code = [int]$LASTEXITCODE
    $dt = [int]((Get-Date) - $t0).TotalSeconds
    Write-Stamp ("EXIT $code  ({0}s)" -f $dt) $log
    return $code
}

$failures = New-Object System.Collections.ArrayList

if (-not $ScoreOnly) {
    # ---------------------------------------------------------------- 1) yume 6 条
    Write-Stamp '===== STAGE 1/5: yume core backfill (6 runs) =====' $logYume
    $argv = @('-u','-m','worldloop.cli','run',
              '--model','yume','--cases','cases/cases.json',
              '--cases-filter','small_empty_room','--steps','4','--resolution','544x960',
              '--model-python','.venv_yume/Scripts/python.exe',
              '--out','results/yume_5b')
    $c = Invoke-Py $pyYume $argv $logYume
    if ($c -ne 0) { $null = $failures.Add("yume run exit=$c") }
    Write-Stamp '===== STAGE 1/5 done =====' $logYume

    # ------------------------------------------------------------ 2) wan OOD 15 条
    Write-Stamp '===== STAGE 2/5: wan OOD backfill (15 runs) =====' $logWanOod
    $argv = @('-u','-m','worldloop.cli','run',
              '--model','wan','--cases','cases_ood/cases.json',
              '--out','results/wan_t2v_ood')
    $c = Invoke-Py $pyWan $argv $logWanOod
    if ($c -ne 0) { $null = $failures.Add("wan_ood run exit=$c") }
    Write-Stamp '===== STAGE 2/5 done =====' $logWanOod

    # --------------------------------------------------------- 3) wan 核心集 13 条
    Write-Stamp '===== STAGE 3/5: wan core backfill (13 runs, 4 filters) =====' $logWanCore
    foreach ($f in @('small_empty_room','brown_photostudio_02','abandoned_bakery__drift','empty_warehouse_01__cf')) {
        Write-Stamp ('--- filter: ' + $f + ' ---') $logWanCore
        $argv = @('-u','-m','worldloop.cli','run',
                  '--model','wan','--cases','cases/cases.json',
                  '--cases-filter',$f,
                  '--out','results/wan_t2v')
        $c = Invoke-Py $pyWan $argv $logWanCore
        if ($c -ne 0) { $null = $failures.Add("wan_core filter=$f exit=$c") }
    }
    Write-Stamp '===== STAGE 3/5 done =====' $logWanCore
} else {
    Write-Stamp '===== ScoreOnly: skipping STAGES 1-3 (inference) =====' $logScore
}

# ------------------------------------------------------------------ 4) score
Write-Stamp '===== STAGE 4/5: score =====' $logScore
$coreExpected = (Get-Content -Raw -LiteralPath (Join-Path $root 'cases\cases.json') | ConvertFrom-Json).cases.Count
$oodExpected  = (Get-Content -Raw -LiteralPath (Join-Path $root 'cases_ood\cases.json') | ConvertFrom-Json).cases.Count

$scores = New-Object System.Collections.ArrayList
$null = $scores.Add(@{ label = 'yume_5b (core)';    results = 'results/yume_5b';     cases = 'cases/cases.json' })
$null = $scores.Add(@{ label = 'wan_t2v (core)';    results = 'results/wan_t2v';     cases = 'cases/cases.json' })
$null = $scores.Add(@{ label = 'wan_t2v_ood (ood)'; results = 'results/wan_t2v_ood'; cases = 'cases_ood/cases.json' })

$extraChecks = @(
    @{ label = 'oracle_sim (core)';     results = 'results/oracle_sim';     cases = 'cases/cases.json';     expected = $coreExpected },
    @{ label = 'static (core)';         results = 'results/static';         cases = 'cases/cases.json';     expected = $coreExpected },
    @{ label = 'oracle_sim_ood (ood)';  results = 'results/oracle_sim_ood'; cases = 'cases_ood/cases.json'; expected = $oodExpected  },
    @{ label = 'static_ood (ood)';      results = 'results/static_ood';     cases = 'cases_ood/cases.json'; expected = $oodExpected  },
    @{ label = 'yume_5b_ood (ood)';     results = 'results/yume_5b_ood';    cases = 'cases_ood/cases.json'; expected = $oodExpected  }
)
foreach ($chk in $extraChecks) {
    $mPath = Join-Path $root ($chk.results + '\metrics.json')
    $scoredCount = 0
    if (Test-Path $mPath) {
        try {
            $mObj = Get-Content -Raw -LiteralPath $mPath | ConvertFrom-Json
            if ($mObj.per_case) { $scoredCount = $mObj.per_case.Count }
        } catch {
            $scoredCount = 0
        }
    }
    if ($scoredCount -lt $chk.expected) {
        Write-Stamp ("adding incomplete dir to score queue: $($chk.label) ($scoredCount/$($chk.expected))") $logScore
        $null = $scores.Add(@{ label = $chk.label; results = $chk.results; cases = $chk.cases })
    }
}

foreach ($s in $scores) {
    Write-Stamp ('--- score: ' + $s.label + ' ---') $logScore
    $argv = @('-u','-m','worldloop.cli','score','--results',$s.results,'--cases',$s.cases)
    $c = Invoke-Py $pyEval $argv $logScore
    if ($c -ne 0) { $null = $failures.Add("score $($s.label) exit=$c") }
}

# ----------------------------------------------------------------- 5) report
Write-Stamp '===== STAGE 5/5: report =====' $logScore
$argv = @('-u','-m','worldloop.cli','report',
          '--results','results/oracle_sim','results/static','results/wan_t2v','results/yume_5b',
                      'results/oracle_sim_ood','results/static_ood','results/yume_5b_ood','results/wan_t2v_ood',
          '--out','docs/RESULTS_leaderboard.md')
$c = Invoke-Py $pyEval $argv $logScore
if ($c -ne 0) { $null = $failures.Add("report exit=$c") }

# ------------------------------------------------------------------ summary
if ($failures.Count -eq 0) {
    Write-Stamp 'ALL STAGES OK' $logScore
} else {
    Write-Stamp ('FAILURES: ' + ($failures -join '; ')) $logScore
}
Write-Stamp ('metrics backup: ' + $backupDir) $logScore
if ($failures.Count -gt 0) { exit 1 } else { exit 0 }
