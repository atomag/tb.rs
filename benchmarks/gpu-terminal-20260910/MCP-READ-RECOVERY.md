# Read-only MCP request recovery — 2026-09-10

## Observed result

One request to `osku.workspace_task` returned:

> This tool call was blocked by OpenAI because we couldn't determine the safety status of the request.

That response contained no MCP server request ID, task ID, or `mcpx_received`
receipt. The preceding full closeout audit had already completed successfully.
This incident therefore does not invalidate or require repeating that audit.
The platform response does not establish a server failure or identify a specific
unsafe instruction.

## Intended request

The request selected action `start`, program `python3`, working directory `.`,
and the existing session `73d73ea7-5697-4109-a2b2-756f42393bae`. Its Python code
loaded three known JSON files under `benchmarks/gpu-terminal-20260910`, printed
selected provenance counters and recorded test elapsed times, and checked whether
`REPORT.md` existed. It contained no subprocess, network access, file write,
delete, credential read, or external transfer. Its exact code was:

```python
import json,pathlib
h=pathlib.Path('benchmarks/gpu-terminal-20260910')
a=json.loads((h/'final-audit.json').read_text())
print({k:a[k] for k in ['archived_files_checked','production_files_checked',
 'current_archived_file_differences','test_only_post_freeze_repair',
 'recovery_only_audit_tool_post_freeze_repair']})
r=json.loads((h/'maintained-final2.json').read_text())
print('regression elapsed',{k:r[k].get('elapsed_s') for k in ['build','serial','cpu']})
print('consumer elapsed',[(x['name'],x['elapsed_s']) for x in
 json.loads((h/'final2-consumers-verified.json').read_text())['runs']])
print('report exists',(h/'REPORT.md').exists())
```

A general process-execution interface exposes a broader capability than this
specific read needs. That capability mismatch is a reason to prefer a dedicated
read interface; it is only a possible contributor to the uncertain safety
classification. The actual classification reason was not supplied.

## Recovery and verification

The OpenAI Help Center article “Developer mode and MCP apps in ChatGPT” and the
official API guide “MCP and Connectors” were consulted. They describe tool/action
permissions, approvals, and MCP error handling. Neither source identifies the
cause of this specific response. No permissions, approvals, or safety controls
were changed.

The provenance header was instead requested through the existing dedicated
`osku.read` action, with `view=file`, path
`benchmarks/gpu-terminal-20260910/final-audit.json`, offset 0, limit 38,
and a 3500-byte maximum. This restricts the request to one explicit file and a
bounded portion of its content, without process execution.

The read succeeded with `mcpx_received=true`, status `succeeded`, request
`req_20260910_5a7a1694f77e9091`. It confirmed 18,742 checked archive files,
1,477 code/configuration entries, no missing archived files, and the two exact
post-freeze consumer repairs. The returned audit revision was
`14516d723a3326ba7afbb2d543a172afb80a7fae9273ced3f5adb74046f27dae`.
The report and tracklist work then continued through normal revision-guarded
workspace actions. The root cause of the original block remains unconfirmed.
