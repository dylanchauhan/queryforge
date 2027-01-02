# QueryForge worklog

Dates are UTC. Each CI number identifies a successful GitHub Actions run.
Shared rental charges are recorded once below. No model score changed
during the first six fixes. Separate per-commit rental times and local
test counts are unavailable unless recorded here.

## 2026-12-31 | First deployment

| Commit | Change and evidence | CI | Outstanding at that point |
|---|---|---:|---|
| e68d8f4 | Load template exports for noninteractive SSH. Manual credential presence check passed after sourcing. | 53039598549 | Verify workspace upload |
| 664b746 | Drop archive ownership preservation after network storage rejected chown (exit 23). Retry reached setup. | 53039721711 | Test both transfers offline |
| 255ad2f | Rehearse bootstrap and payload copies with the same flags. Check 300 references. | 53039727418 | Resolve model download failure |
| dbebaff | Disable inherited hf_transfer acceleration because the isolated environment lacked its optional package. | 53041297474 | Check failure cleanup |
| 3a79267 | Exercise inherited setting on mocked success and failure paths. 55 local tests passed. | 53041302247 | Watch retry logs |
| 3df10a1 | Follow job.log by name with tail -F because sync replaces the file. | 53041305823 | Verify final sync and evaluation |

The first two launches failed before training. The earlier billing snapshot
showed $0.194 compute (roughly 13 minutes at $0.89/h) and $0.006 storage.
These charges are included in cumulative spending.

## 2026-12-31 | b00cd47 | First paired validation and pilot preparation

Run qf-combined-20261231T214258Z completed 250 updates and 900 predictions.
Base, two-shot and SFT scored 143, 145 and 186 of 300. SFT gained 14.3
points over base and validity rose from 63.3% to 77.0%. Audited 114 misses,
aligned screening with training sampling and added input checks and offline
reward replay. 58 local tests passed, CI 53045639584 passed. Offline staging
covered 32 candidates and 34 SQLite files. No paid GRPO. Pilot approval pending.

One RTX 4090 from launcher timestamp 21:42:58 to exit marker 21:54:42
spans 704 seconds (0.1956 GPU-hours including setup and evaluation).
Training took 227.62 seconds within that window. At $0.90/h the window
cost about $0.176. The observed balance change across the retry was about
$0.21 including overhead. Exact per-run invoice and total rental seconds
were unavailable. Cumulative balance draw was $0.41, leaving $19.59 of $20
at review. Both pods stopped. Persistent storage continues at $0.005/h.

## 2026-12-31 | Review of b00cd47 and offline launch guards

Matched the documented SSH check to the launcher and required SFT_RUN
before staging to avoid a Python KeyError. Kept empty selection nonzero
so incomplete pilots cannot pass review. Added regression labels to
the audit and explained join risk in RESULTS.md. No score or reward changes.
58 offline tests passed excluding test_learning.py, plus bash syntax.
No new GPU time or compute cost. See this entry's commit for CI and hash.
Next decision requires explicit pilot approval, live rate and cumulative spend.

## 2027-01-01 UTC | GRPO pilot and full-run preparation

Previous review ba6b03b passed CI 53059951266. The approved ten-step pilot
selected 17/32 prompts. Reward replay passed, with 9/10 informative groups.
Screening and training totaled 53.84 seconds (about $0.013 at $0.90/h).
Balance fell about $0.07 across the launch window including overhead.
Cumulative draw was $0.54. Shutdown confirmed. No new validation score.

Full 150-step run approved from original SFT with a $1 limit. Added automatic
four-way validation because the previous job ended after optimization.
Offline staging verified 256 candidates, 87 training databases, zero overlap
and 300 validation rows. Six prompts compacted, maximum 1,022 tokens.
58 offline tests passed plus two subtests and shell syntax. Full run awaits
user pod restart and SSH launch. No new compute for preparation. Check
same-run paired gains and regressions before deciding on further training.

### 2026-12-31 Pacific | Full GRPO validation

Following 017b4d6 (CI 53092676506 passed), recorded the approved 150-step
run qf-grpo-20270101T053719Z to test whether execution rewards improve SFT.
Exit 0, 1,200 paired predictions verified. GRPO 187/300 vs SFT 186/300
(five gained, four lost). Validity rose from 77% to 78%. Join accuracy
fell from 33/102 to 32/102. See RESULTS.md for uncertainty. No code changes.
RTX 4090 launch to exit marker 18m34s, approximately $0.28 at $0.90/h,
excluding idle time. Console confirmed stopped. Keep SFT as reference.
Review nine flips before deciding on further GPU work. Frozen tests untouched.

### 2027-01-01 UTC | PR #1 follow-up

bc5e82b passed CI 53097687899 and 53097685961. Replayed 600 validation
predictions and 600 training completions locally to investigate the net
+1/300. All grades matched. Missing columns fell 67 to 64. At least four
empty matches earned undeserved full credit. Documented all nine flips,
two optional experiments and a proposed one-time frozen evaluation.
Changed only the full GRPO budget default to $1 to match its existing cap.
Shell syntax, four budget checks and evaluation snippet syntax passed.
Local pytest passed 57 tests and two subtests, one skipped and one
generated-data test deselected. See PR checks for this commit's CI.
No new GPU time or spend. Estimated cumulative $0.82 of $20 at shutdown.
No tests unsealed. Await owner merge and separate evaluation approval.

### 2027-01-01 UTC | Diagnose limited GRPO movement

PR #1 merged at 479a9c9. Head 2f46489 passed CI 53122124160 and
53122118297. Replayed 1,024 screening outputs and 600 completions.
99/150 groups contrasted success and failure. GRPO update norm was about
2% of SFT's. Added offline diagnostics and a training-only empty-reference
filter to avoid rewarding accidental matches. Historical replay retains
128/135 prompts under the new rule. Original pilot replay passed.
Local pytest 58 passed, two subtests passed, one skip, one deselection
(generated references). See PR checks for this commit. No accuracy change
measured. SFT 186/300, GRPO 187/300. Zero new GPU time or spend, estimated
$0.82 cumulative at last shutdown. Decide on a filter-only comparison or
lock existing models. No frozen evaluation or rental authorized here.

### 2027-01-01 UTC | Execution fallback replay

After 4a45a59, checked if the original model could rescue invalid SQL.
Local replay and fallback unit test passed. GRPO alone stays at 187/300.
The first executable of GRPO, base and two-shot reached 201/300 on saved
validation outputs. No retraining, frozen data access or GPU charges.
CI tracked on PR #2. Decide separately whether 116 retries per 300 questions
justify a live implementation. Keep this exploratory result separate.

### 2027-01-01 UTC | Week 3 recap and approved filter comparison

PR #2 merged at 30bd9ea. Head 9fe75b4 passed CI 53124343919 and
53124339431. Created and rendered the four-page Week 3 PDF under runs/.
Offline GRPO transfer preflight verified the same SFT hash, byte-identical
256 candidates, 87 training databases, zero overlap and no frozen uploads.
Only exclude_empty_gold changed. Prepared a local Mac launch helper
(shell syntax checked) for the approved $0.50 experiment. Direct pod SSH
is outside the session network allowlist. GPU stopped at preflight, zero
new GPU time. Estimated cumulative spend $0.87 including storage.
No new scores. Compare against GRPO 187/300 after the user launches.
Frozen tests remain sealed.

### 2027-01-02 UTC | Filter-only run after aa8677f

Exit 0. Verified 1,200 paired predictions and replayed screening, training
and fallback. GRPO 188/300 (+1), fallback 199/300 (−2). See RESULTS.md.
Launch to exit 18m23s (~$0.28 at $0.90/h). Confirmed stopped. Estimated
cumulative spend $1.27 including storage. No frozen tests. PR checks track
CI. Decide whether to lock models before more tuning. No new run approved.

### 2027-01-02 UTC | Archive final replies

PR #4 head a547c03 passed CI 53260510536 and 53260507330. Added a
verbatim reply rule to AGENTS.md and the first Pacific-time reply file
for consistent handoffs. Checked Markdown whitespace and reply text.
See PR checks for CI. No metric changes, GPU time or new charges.
Await merge and separate approval for any higher-rate experiment.

### 2027-01-02 UTC | Final learning rate experiment

Main 88af8ed passed CI 53261478274. Registered rule and configuration
f8827e8 before validation. Doubled the v2 learning rate to 1e-5 for 150
steps to test update size. Keychain sync recovered the detached run
without restarting training. Exit 0, 1,200 paired predictions, verified
adapter hashes and replayed screening and 600 training scores. Found
a synthetic ID shortcut. Locked v3 at 194/300 (+8 vs SFT, +7 vs v1).
Local pytest had 59 passes, one skip and one deselection. See PR checks
for CI. Launch to exit 18m26s (~$0.28 at $0.90/h, $1 cap). Confirmed
stopped. Estimated cumulative $1.56 from credit usage. No more training.
Await PR review and separate approval before any frozen evaluation.
