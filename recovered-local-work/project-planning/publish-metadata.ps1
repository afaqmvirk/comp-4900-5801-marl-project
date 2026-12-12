$ErrorActionPreference = 'Stop'
$repo = 'afaqmvirk/comp-4900-5801-marl-project'
$dir = $PSScriptRoot
$plan = Get-Content -Raw -LiteralPath (Join-Path $dir 'plan.json') | ConvertFrom-Json
$existingMilestones = gh api "repos/$repo/milestones?state=all&per_page=100" | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Cannot list milestones' }
$milestoneMap = @{}
foreach ($item in $plan.milestones) {
  $existing = $existingMilestones | Where-Object title -eq $item.title | Select-Object -First 1
  if ($null -eq $existing) {
    $payload = @{title=$item.title; description=$item.description; state='open'}
    $payloadPath = Join-Path $dir ('milestone-' + $item.key + '.json')
    $payload | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $payloadPath -Encoding utf8
    $created = gh api --method POST "repos/$repo/milestones" --input $payloadPath | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { throw ('Cannot create milestone ' + $item.key) }
    $milestoneMap[$item.key] = $created.number
  } else { $milestoneMap[$item.key] = $existing.number }
}
$labelSpecs = @(
  @{name='project-plan';color='5319e7';description='Lunar mapping project delivery plan'},
  @{name='planning';color='d4c5f9';description='Rules, protocol and unresolved decisions'},
  @{name='environment';color='0e8a16';description='Simulator, communication and provenance'},
  @{name='learning';color='1d76db';description='Policies, rewards, training and automation'},
  @{name='evaluation';color='fbca04';description='Baselines, metrics, experiments and analysis'},
  @{name='delivery';color='c2e0c6';description='Reproducibility, report and presentation'}
)
$existingLabels = gh api "repos/$repo/labels?per_page=100" | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Cannot list labels' }
foreach ($label in $labelSpecs) {
  if ($null -eq ($existingLabels | Where-Object name -eq $label.name | Select-Object -First 1)) {
    $payloadPath = Join-Path $dir ('label-' + $label.name + '.json')
    $label | ConvertTo-Json | Set-Content -LiteralPath $payloadPath -Encoding utf8
    $null = gh api --method POST "repos/$repo/labels" --input $payloadPath
    if ($LASTEXITCODE -ne 0) { throw ('Cannot create label ' + $label.name) }
  }
}
$milestoneMap | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $dir 'milestone-map.json') -Encoding utf8
$milestoneMap | ConvertTo-Json -Compress
