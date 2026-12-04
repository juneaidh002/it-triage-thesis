# Moves superseded data and audit files into data\archive\. Nothing is deleted.
# Dry run first:  .\archive_old_data.ps1 -DryRun     Then:  .\archive_old_data.ps1
param([switch]$DryRun)
$d = Join-Path $PSScriptRoot "data"
$a = Join-Path $d "archive"
$items = @(
  # synthetic tickets: keep only final_v3_*
  "tickets\synthetic\final_v1_input.jsonl","tickets\synthetic\final_v1_labels.jsonl","tickets\synthetic\final_v1_rejected.jsonl",
  "tickets\synthetic\final_v2_input.jsonl","tickets\synthetic\final_v2_labels.jsonl","tickets\synthetic\final_v2_changes.csv",
  "tickets\synthetic\pilot_22_input.jsonl","tickets\synthetic\pilot_22_labels.jsonl",
  "tickets\synthetic\tickets_seed*",
  # audits: keep only gold_set_v1_fixed.xlsx
  "audits\gold_set_v1.xlsx","audits\review_final_v1.csv","audits\ticket_audit_with_comments.xlsx","audits\review_v2_all250.xlsx",
  # runbook working copies
  "runbooks_backup_before_aliases","runbooks_verified_proposed"
)
foreach ($i in $items) {
  foreach ($src in (Get-ChildItem -Path (Join-Path $d $i) -ErrorAction SilentlyContinue)) {
    $rel  = $src.FullName.Substring($d.Length + 1)
    $dest = Join-Path $a $rel
    if ($DryRun) { "would move: $rel" ; continue }
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    Move-Item -Path $src.FullName -Destination $dest
    "moved: $rel"
  }
}
