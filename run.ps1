$ErrorActionPreference = "Stop"

function Get-EnvOrDefault {
    param(
        [string]$Name,
        [string]$DefaultValue
    )
    $value = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrWhiteSpace($value)) {
        return $DefaultValue
    }
    return $value
}

$PythonBin = Get-EnvOrDefault "PYTHON_BIN" "python"
$LlmConfigPath = Get-EnvOrDefault "LLM_CONFIG_PATH" "config/llm.yaml"
$ModelName = Get-EnvOrDefault "MODEL_NAME" "example/default-model"
$TaskConfig = Get-EnvOrDefault "TASK_CONFIG" "config/tasks/generated_tasks.yaml"
$TaskFilter = Get-EnvOrDefault "TASK_FILTER" ""
$ConfigOverride = Get-EnvOrDefault "CONFIG_OVERRIDE" ""

$CmdArgs = @(
    "-m", "run_task",
    "--task-config", $TaskConfig,
    "--llm-config", $LlmConfigPath,
    "--model", $ModelName
)

if (-not [string]::IsNullOrWhiteSpace($TaskFilter)) {
    $CmdArgs += @("--task-filter", $TaskFilter)
}
if (-not [string]::IsNullOrWhiteSpace($ConfigOverride)) {
    $CmdArgs += @("--config", $ConfigOverride)
}

Write-Host "=== run.ps1 ==="
Write-Host "Task config : $TaskConfig"
Write-Host "Model       : $ModelName"
Write-Host "Task filter : $(if ([string]::IsNullOrWhiteSpace($TaskFilter)) { 'all' } else { $TaskFilter })"
Write-Host "=============="

& $PythonBin @CmdArgs
exit $LASTEXITCODE
