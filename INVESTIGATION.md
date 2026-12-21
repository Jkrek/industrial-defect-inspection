# Does a panel improve quality triage?

A detector can locate an unusual patch. A reviewer still needs shift context and a procedure to check. This experiment separates the two tasks. **All manufacturing records and procedure text here are fictional.** No employer information, photos or factory systems are involved.

## Reproduce the comparison

[CPU run](https://github.com/Jkrek/industrial-defect-inspection/actions/runs/50708370371) · [Decisions and tool traces](benchmarks/triage_eval.json) · [Challenge definitions](run_investigations.py) · [Simulated records](line_records.json)

| Follow-up selector | Correct / 12 | Median inference time |
|---|---:|---:|
| Explicit matching rules | 12 | No model call |
| One Qwen investigator | 3 | 0.77 s |
| Four investigators, skeptic and quality lead | 5 | 7.66 s |

The [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) panel matched the escalation label on only one of the six cases that required it. The quality lead can disagree with the other agents. The app always shows the rule first, labels disagreements and leaves disposition with a human.

Each investigator sees an alert summary and shift ID in the overall case, starts with one evidence source, chooses a second from a closed menu, and votes. The skeptic challenges one alternative. The lead reads the four sources and votes with that dissent in view. Ten constrained choices use the same weights under different roles. One investigator receives the same full evidence in a single call. Inputs never contain image bytes. Only the vision record includes the detector alert. Scores and hotspot coordinates are for the reviewer. Recorded decisions are keyed to the exact evidence, including alert state. Different photos that produce the same alert on the same line deliberately share one model run.

## Where the measurable benefit came from

A shift signal plus a corresponding maintenance event supports a check. Zero or multiple matching pairs require escalation. The procedure retriever builds a query from the matching signals and ranks fictional manual passages by token overlap normalized by passage length. The top two included the required procedure in **9/12** cases. In all three conflict cases both slots went to specific procedures. A separate check now puts SIM-90 first on ambiguous cases. That raises required-procedure coverage to **12/12** on the same examples. It does not retroactively change model inputs or scores.

These 12 hand-built cases test conformance to known rules. The rules encode the policy used to label them, and the retrieval query also uses those rules. This is a functional check, with no evidence of real root-cause accuracy. The additional exhaustive test covers all 64 binary signal combinations. Neither test measures improvements in image detection. Unknown equipment, incomplete logs and new defect types need independent validation.

## Run a case

1. Run the dashboard as described in the [README](README.md). Select **Line 4** and **Faint scratch**. The defect can be below threshold while conflicting shift records still require review.
2. Expand the vote trace. Review the work orders, patch location, prior and current flag counts, and procedure IDs. The local acknowledgement resets when the example changes. Export downloads the report to your device without image data.
3. The optional on-device button appears only if a browser already has the [Prompt API](https://developer.chrome.com/docs/ai/prompt-api) available. Its model can differ from Qwen. Ten choices are allowed with a 90 second timeout. If unavailable, the offline examples remain usable.

Run `python score_triage.py` and `python -m unittest -v` to check the published experiment without downloading weights. To repeat inference, run the [manual workflow](.github/workflows/agents.yml) or install `llama-cpp-python==0.3.38` in an isolated Python 3.11 environment and use `python run_investigations.py /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --evaluate`. The workflow pins the weights by revision and checksum. Times exclude loading the model and are hardware dependent. No paid API is involved.
