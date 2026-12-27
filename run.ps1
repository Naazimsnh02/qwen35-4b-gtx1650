param(
    [string]$Prompt = "What is the capital of Japan? Reply with just the city.",
    [int]$Context = 4096,
    [int]$Tokens = 384,
    [switch]$Fast,
    [ValidateSet("Original","Fast","Cuda","Balanced")]
    [string]$Mode = "Original"
)
$ErrorActionPreference = 'Stop'
if ($Fast) { $Mode = 'Fast' }
$exe = "$PSScriptRoot\tools\llama-cli.exe"
$model = 'Qwen3.5-4B-Q4_K_M.gguf'
$options = @('-ub','256')
if ($Mode -ne 'Original') {
    $model = 'Qwen3.5-4B-head4.gguf'
    $options = @('-ub','64','--temp','0','--seed','42','--spec-type','draft-mtp','--spec-draft-n-max','1')
}
$prior = $env:QWEN75
try {
    if ($Mode -in 'Cuda','Balanced') {
        $exe = "$PSScriptRoot\tools\sm75\llama-cli.exe"
        $env:QWEN75 = '5'
        if ($Mode -eq 'Balanced') { $model = 'Qwen3.5-4B-balanced.gguf' }
    }
    & $exe -m "$PSScriptRoot\models\$model" -ngl 99 -fa on -c $Context -n $Tokens --reasoning off --single-turn -p $Prompt @options
    $code = $LASTEXITCODE
} finally {
    $env:QWEN75 = $prior
}
exit $code
