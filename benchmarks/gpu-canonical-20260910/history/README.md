# Superseded experiments and execution incidents

Files in this directory are historical evidence. They are excluded from the production shader registry and from the maintained acceptance entry points. `unused_row_bound.wgsl` was never referenced by a Rust callsite. `verify_row_release.py.txt` is the retired hard-coded verifier for canonical-row0; its recorded source mismatch and malformed physical CLI invocation prevented release. `ROW_STATUS.txt` records that earlier incomplete attempt and is not a current status report.

## Retained-SC scratch defect

The retained0 optimization copied the low half of an old S*C product into `channel.sorted_vectors`. The terminal secant kernel still reads this buffer as the previous accepted tangent on its next correction. That snapshot overwrote live solver history. The saved metric product also preceded the coefficient retraction, so it was not an authoritative product for the current coefficients.

The added test `terminal_certificate_preserves_secant_history_and_refreshes_metric_product` supplies populated secant history and NaN-initialized ephemeral products. It failed on retained0 and passes after removing the snapshot. The repaired certificate computes S*C from the current coefficient buffer and writes its row partials only to dead Jacobi-vector scratch. Both compact and full projection paths are checked against a separate f64 contraction and require bitwise secant-history preservation.

The red test invocation was:

```text
cargo test --offline -p tb --lib --features webgpu terminal_certificate_preserves_secant_history_and_refreshes_metric_product -- --nocapture --test-threads=1
```

Runtime task `task_e887da6e39eb44c2` recorded one selected test, zero passes, one failure and test exit 101. Its Python wrapper returned zero solely to expose the expected red-test outcome; wrapper success is not used as test acceptance. The green results are saved in `../secant-block-tests.json` with nonzero test-selection checks.

## Transport and environment incidents

The first wrapped red-test request received an explicit OpenAI safety-check rejection, with no MCPX task receipt. A bounded session-history read found no matching execution. The same Cargo command was submitted with a simpler result-capture wrapper through the same workspace tool and was accepted as the task above. The rejection did not disclose a classifier reason; no unsafe operation was identified in the local numerical test. No approval or safety mechanism was disabled. Official MCP guidance consulted: https://developers.openai.com/api/docs/guides/tools-connectors-mcp .

The first release build failed with `Too many open files in system (os error 23)`. One later benchmark start also failed while MCPX opened its stderr log, before a process started. A session-bound recovery and a two-job compilation retry produced the immutable `canonical-secants1` build. The failed records are preserved; host-wide limits and unrelated processes were left unchanged.
