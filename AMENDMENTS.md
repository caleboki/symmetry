# Implementation clarifications

| Date | Approved clarification | Reason |
| --- | --- | --- |
| 2026-12-02 | Each round allows two format retries. Reject a malformed reply as a unit, record one format error, and return feedback for each tool call or a user message for a text reply. A third malformed reply in the same round counts as invalid code, or as missing submission for a reply without a tool call. Retries use the same session token allowance. | Caleb approved this clarification so a correctable interface mistake does not end an experiment. Logging preserves the frequency of these mistakes for comparison across setups. |
