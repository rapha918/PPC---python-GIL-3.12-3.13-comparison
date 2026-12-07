
param([double]$Scale = 1.0, [int]$Tier = 3)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path "results\final" | Out-Null
Start-Transcript -Path "results\final\run_final_log.txt" -Append | Out-Null

$ALL    = @("3.10", "3.12", "3.13", "3.13t-gil1", "3.13t-gil0")
$SUB    = @("3.10", "3.12", "3.13t-gil1", "3.13t-gil0")  
$PCORES = "0,2,4,6,8,10,12,14" 
$ECORES = "16-23"
$SMT    = "0-15"                 

Write-Host "Active power plan:"
powercfg /getactivescheme
uv python install 3.10 3.12 3.13 3.13t

$script:t0All = Get-Date

function Run-Grid {
    param(
        [string]$Name,
        [string[]]$Labels,
        [int[]]$Threads,
        [string]$Cpus,
        [int]$Blocks,
        [switch]$Private,
        [string]$BenchArgs = ""
    )
    $out  = "results\final\$Name.csv"
    $done = "$out.done"
    if (Test-Path $done) { Write-Host "[skip] $Name (already done)"; return }

    $nb = [Math]::Max(3, [int][Math]::Round($Blocks * $Scale))
    $cmd = @("run", "--no-project", "python", "run_experiments.py", "--labels") + $Labels +
           @("--threads") + $Threads +
           @("--reps", "3", "--blocks", "$nb", "--canary", "3.12", "--canary-every", "8",
             "--cooldown", "5", "--out", $out)
    if ($Cpus)      { $cmd += @("--cpus", $Cpus) }
    if ($Private)   { $cmd += "--private-data" }
    if ($BenchArgs) { $cmd += @("--bench", "bench_workloads.py", "--bench-args", $BenchArgs) }

    $t0 = Get-Date
    Write-Host ("[start] {0}  blocks={1}  {2}" -f $Name, $nb, (Get-Date -Format s))
    & uv @cmd
    $code = $LASTEXITCODE
    $mins = [Math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    if ($code -eq 0) {
        New-Item -ItemType File -Path $done -Force | Out-Null
        Write-Host ("[done]  {0}  {1} min" -f $Name, $mins)
    } else {
        Write-Host ("[FAILED] {0} (exit code {1}) after {2} min - continuing with the next grid" -f $Name, $code, $mins)
    }
}

# ---- Tier 1: the core of RQ1 and RQ2 -------------------------------------------------------
Run-Grid -Name "matmul_private_P"       -Labels $ALL -Threads 1,2,4,8        -Cpus $PCORES -Blocks 8 -Private
Run-Grid -Name "matmul_shared_P"        -Labels $ALL -Threads 1,2,4,8        -Cpus $PCORES -Blocks 8
Run-Grid -Name "matmul_private_default" -Labels $ALL -Threads 1,2,4,8,16,24  -Cpus ""      -Blocks 5 -Private

# ---- Tier 2: hybrid CPU / SMT and the other workloads ---------------------------------------
if ($Tier -ge 2) {
Run-Grid -Name "matmul_private_E"       -Labels $ALL -Threads 1,2,4,8        -Cpus $ECORES -Blocks 4 -Private
Run-Grid -Name "matmul_private_SMT"     -Labels $ALL -Threads 16             -Cpus $SMT    -Blocks 6 -Private
Run-Grid -Name "fib_private_P"          -Labels $ALL -Threads 1,2,4,8        -Cpus $PCORES -Blocks 5 -Private -BenchArgs "--workload fib"
Run-Grid -Name "fib_shared_P"           -Labels $ALL -Threads 1,2,4,8        -Cpus $PCORES -Blocks 5          -BenchArgs "--workload fib"
}

# ---- Tier 3: lock contention sweep (same interpreters as the earlier lock runs, plus 3.10) -----------------------------
if ($Tier -ge 3) {
Run-Grid -Name "lock_shared_w20"        -Labels $SUB -Threads 1,2,4,8 -Cpus $PCORES -Blocks 5          -BenchArgs "--workload lock --work 20"
Run-Grid -Name "lock_private_w20"       -Labels $SUB -Threads 1,2,4,8 -Cpus $PCORES -Blocks 5 -Private -BenchArgs "--workload lock --work 20"
Run-Grid -Name "lock_shared_w200"       -Labels $SUB -Threads 1,2,4,8 -Cpus $PCORES -Blocks 5          -BenchArgs "--workload lock --work 200 --size 100000"
Run-Grid -Name "lock_private_w200"      -Labels $SUB -Threads 1,2,4,8 -Cpus $PCORES -Blocks 5 -Private -BenchArgs "--workload lock --work 200 --size 100000"
Run-Grid -Name "lock_shared_w2000"      -Labels $SUB -Threads 1,2,4,8 -Cpus $PCORES -Blocks 5          -BenchArgs "--workload lock --work 2000 --size 10000"
Run-Grid -Name "lock_private_w2000"     -Labels $SUB -Threads 1,2,4,8 -Cpus $PCORES -Blocks 5 -Private -BenchArgs "--workload lock --work 2000 --size 10000"
}

$total = [Math]::Round(((Get-Date) - $script:t0All).TotalMinutes, 1)
Write-Host ""
Write-Host "Finished in $total min. Grids completed:"
Get-ChildItem "results\final\*.done" | ForEach-Object { Write-Host ("  " + $_.Name.Replace(".csv.done", "")) }
Write-Host "Next: uv run --no-project --with pandas --with matplotlib python compare.py results\final\*.csv --outdir results\final\compare"
Stop-Transcript | Out-Null
