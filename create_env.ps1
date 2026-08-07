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
$TasksDir = Get-EnvOrDefault "TASKS_DIR" "data/tasks"
$EnvsDir = Get-EnvOrDefault "ENVS_DIR" "./test_envs"
$EnvBackend = Get-EnvOrDefault "ENV_BACKEND" "auto"
$TaskFormat = Get-EnvOrDefault "TASK_FORMAT" "auto"
$PythonExecutable = Get-EnvOrDefault "PYTHON_EXECUTABLE" ""
$ReuseTaskVenv = Get-EnvOrDefault "REUSE_TASK_VENV" "true"
$LlmConfigPath = Get-EnvOrDefault "LLM_CONFIG_PATH" "config/llm.yaml"
$ModelName = Get-EnvOrDefault "MODEL_NAME" "example/default-model"
$OutputYaml = Get-EnvOrDefault "OUTPUT_YAML" "config/tasks/generated_tasks.yaml"
$TaskFilter = Get-EnvOrDefault "TASK_FILTER" ""

$CmdArgs = @(
    "-m", "code_cleaner", "env-setup",
    "--tasks-dir", $TasksDir,
    "--envs-dir", $EnvsDir,
    "--env-backend", $EnvBackend,
    "--task-format", $TaskFormat,
    "--llm-config", $LlmConfigPath,
    "--model", $ModelName,
    "--output-yaml", $OutputYaml
)

if (-not [string]::IsNullOrWhiteSpace($TaskFilter)) {
    $CmdArgs += @("--task-filter", $TaskFilter)
}
if (-not [string]::IsNullOrWhiteSpace($PythonExecutable)) {
    $CmdArgs += @("--python-executable", $PythonExecutable)
}
if ($ReuseTaskVenv.ToLowerInvariant() -eq "true") {
    $CmdArgs += "--reuse-task-venv"
} else {
    $CmdArgs += "--no-reuse-task-venv"
}

Write-Host "=== create_env.ps1 ==="
Write-Host "Tasks dir   : $TasksDir"
Write-Host "Envs dir    : $EnvsDir"
Write-Host "Env backend : $EnvBackend"
Write-Host "Task format : $TaskFormat"
Write-Host "Model       : $ModelName"
Write-Host "Output YAML : $OutputYaml"
Write-Host "Task filter : $(if ([string]::IsNullOrWhiteSpace($TaskFilter)) { 'all' } else { $TaskFilter })"
Write-Host "======================"

& $PythonBin @CmdArgs
exit $LASTEXITCODE
