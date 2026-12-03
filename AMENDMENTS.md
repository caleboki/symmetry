# Implementation clarifications

| Date | Approved clarification | Reason |
| --- | --- | --- |
| 2026-12-02 | Each round allows two format retries. Reject a malformed reply as a unit, record one format error, and return feedback for each tool call or a user message for a text reply. A third malformed reply in the same round counts as invalid code, or as missing submission for a reply without a tool call. Retries use the same session token allowance. | Caleb approved this clarification so a correctable interface mistake does not end an experiment. Logging preserves the frequency of these mistakes for comparison across setups. |
| 2026-12-02 | Report observed positions, velocities, ASF residuals and noise floors to four decimal places for every setup. Compute the diagnostics before rounding. | The reporting increment is 0.0001 in a simulator with measurement noise of 0.01. Shorter tool replies reduce prompt token use. |
| 2026-12-02 | Gemma 4 returns reasoning in assistant message content inside `<thought>` blocks. Remove those blocks, including any truncated block, and the message level thought flag from the history sent back to Gemma. Keep the original replies and usage in the journal and preserve tool call signatures in history. | Neither model receives its earlier reasoning as conversation text. The first Gemma calibration session (baseline, inverse square, seed 101) ran before this fix. Its original journal is archived under `symworlds/runs/archive/2026-12-02-before-thought-filter/` and excluded from calibration and scoring. |

## Approved design amendments

| Date | Amendment |
| --- | --- |
| 2026-12-02 | Capable model changed from Gemini 3.8 Flash to Gemini 3.5 Flash Lite before any agent session, because the free tier allows 20 requests per day for 3.8 Flash (about one session per day) against 500 for 3.5 Flash Lite. |
| 2026-12-02 | The weaker model is Gemma 4 26B A4B (`gemma-4-26b-a4b-it`), served by the Gemini API free tier instead of vLLM on Kaggle. The registration named Gemma 4 as a candidate. Calibration showed requests stayed under about 3,500 tokens, which fits the free tier. Hosting both models on the same provider path also avoids the risk of setting up Kaggle before December 4. The hosted weights cannot be pinned, so the journals record run dates. A rerun with open weights is planned as follow up work. Gemma's pilot budget will come from its own five calibration sessions. |
| 2026-12-02 | Set `reasoning_effort` to `minimal` for Gemma 4 26B A4B (`gemma-4-26b-a4b-it`). With default reasoning, three consecutive replies in round 1 hit the 4,096 token reply limit before producing a tool call. Each reported 4,093 generated tokens and zero visible completion tokens. Flash Lite sessions show no hidden reasoning under the provider default. Minimal reasoning brings the two models closer while both retain temperature 1.0, `max_tokens` of 4,096, the same session budget procedure and all other study settings. The second Gemma calibration session used the previous setting. Its journal is archived under `symworlds/runs/archive/2026-12-02-before-minimal-reasoning/` and excluded from calibration and scoring. |
| 2026-12-03 | Before each request on a quota ledger, estimate the prompt from the last reported prompt token count plus the newly added messages and tool definitions. Estimate new input at one token per 1.5 serialized UTF-8 bytes, using the full input for the first request. If the estimate exceeds the configured tokens per minute, end the session as `context_limit`. Gemma's Gemini free tier allows 16,000 tokens per minute, so waiting cannot make a larger prompt fit. Count this terminal failure separately by setup because Falsify Tool sessions carry more data per experiment. |

## Proposed pilot budget

| Date | Status | Proposal | Evidence |
| --- | --- | --- | --- |
| 2026-12-02 | Approved by Caleb | 2250 generated tokens per pilot session across all setups (1.5 × the calibration maximum of 1468, rounded up, as the registered plan specifies) | Maximum across five gemini-3.5-flash-lite calibration sessions with seed 101. 5 final submissions and 0 truncated replies. |
| 2026-12-03 | Approved by Caleb | 15300 generated tokens per pilot session across all setups (1.5 × the calibration maximum of 10195, rounded up to the next multiple of 50) | Maximum across five gemma-4-26b-a4b-it calibration sessions with seed 101. 4 final submissions and 1 truncated replies. |
