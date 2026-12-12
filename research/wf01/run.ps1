param(
  [Parameter(Mandatory=$true)][string]$Workspace,
  [string[]]$Arms=@('W0','W1','W2'),
  [string]$Model='gpt-6-astra'
)
$ErrorActionPreference='Stop'
$enc=[Text.UTF8Encoding]::new($false)
$source=Join-Path $Workspace 'evidence/sources'
$inputs=Join-Path $Workspace 'evidence/inputs'
$armRoot=Join-Path $Workspace 'evidence/cli_preflight'
$root=Join-Path $env:TEMP ('wf01-offline-'+[Guid]::NewGuid().ToString('N'))
$visible=Join-Path $root 'case'
New-Item -ItemType Directory -Path $visible -Force|Out-Null
foreach($name in 'state.md','evidence.txt','fixtures.md'){Copy-Item -LiteralPath (Join-Path $inputs $name) -Destination $visible}
foreach($name in 'gacp-context.md','gacp-project.json','gacp-bootstrap.json','gacp-README.md'){Copy-Item -LiteralPath (Join-Path $source $name) -Destination $visible}
$common=[IO.File]::ReadAllText((Join-Path $inputs 'prompt.md'))
$rules=[IO.File]::ReadAllText((Join-Path $Workspace 'candidate/RULES.md'))
$state=[IO.File]::ReadAllText((Join-Path $inputs 'state.md'))
$full=@(foreach($n in 'gacp-README.md','gacp-bootstrap.json','gacp-project.json','gacp-context.md'){
 [IO.File]::ReadAllText((Join-Path $source $n))
}) -join "`n"
$variants=@{
 W0=@{ task=(Join-Path $source 'issue-26.md'); rules=$full+"`n"+$state}
 W1=@{ task=(Join-Path $armRoot 'W1.md'); rules=$rules+"`n"+$state}
 W2=@{ task=(Join-Path $armRoot 'W2.md'); rules=$rules}
}
$env:HTTP_PROXY='http://127.0.0.1:17897'
$env:HTTPS_PROXY=$env:HTTP_PROXY
foreach($id in $Arms){
 $task=[IO.File]::ReadAllText($variants[$id].task)
 $r=$variants[$id].rules
 $prompt="$common`n共有生效材料`n$r`n待审查任务定义`n$task"
 $meta=@{arm=$id; task_chars=$task.Length;task_bytes=$enc.GetByteCount($task);
    initial_rules_chars=$r.Length; initial_rules_bytes=$enc.GetByteCount($r);
    prompt_bytes=$enc.GetByteCount($prompt);model_alias=$Model;effort='medium';sandbox='read-only';
    input_names=@(Get-ChildItem $visible -File|ForEach-Object Name)}
 $output=Join-Path $root "$id.jsonl"
 $errors=Join-Path $root "$id.stderr"
 $answer=Join-Path $root "$id.answer.md"
 $OutputEncoding=$enc
 $prompt | & codex -a never exec --ignore-user-config --ephemeral --sandbox read-only --skip-git-repo-check --cd $visible --model $Model -c 'model_reasoning_effort="medium"' --json --output-last-message $answer - 1> $output 2> $errors
 $meta.exit=$LASTEXITCODE
 [IO.File]::WriteAllText((Join-Path $root "$id.meta.json"),($meta|ConvertTo-Json -Depth 5),$enc)
 "WF01_RUN arm=$id exit=$($meta.exit) path=$root"
}
