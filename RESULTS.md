# Spider validation • Qwen2.5-Coder-0.5B-Instruct

All four runs used the same 113 questions, Apple Silicon CPU, llama.cpp
F16, greedy decoding, at most 1,024 prompt tokens and 256 generated tokens.
These development measurements are separate from the planned Transformers BF16
GPU comparison. No frozen tests were used to tune the model or prompt.

| Prompt | Correct | Accuracy and 95% interval | Valid | Timeouts | Mean | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original zero-shot | 41 | 36.3% (27.4–45.1) | 62.8% | 0 | 1.01s | 0.93s | 1.86s |
| Original two-shot | 34 | 30.1% (22.1–38.1) | 54.0% | 0 | 1.32s | 1.19s | 2.49s |
| Linked zero-shot | 42 | 37.2% (29.2–45.1) | 62.8% | 0 | 1.10s | 0.95s | 2.10s |
| Linked two-shot | 33 | 29.2% (21.2–37.2) | 53.1% | 0 | 1.38s | 1.37s | 2.71s |

## Why execution failed

| First failure category | Original zero | Original two | Linked zero | Linked two |
|---|---:|---:|---:|---:|
| Unknown column or alias | 39 | 49 | 38 | 49 |
| Unknown table | 1 | 0 | 1 | 0 |
| Ambiguous column | 1 | 0 | 1 | 1 |
| Aggregate misuse | 1 | 1 | 1 | 1 |
| Reached 256 tokens | 0 | 2 | 1 | 2 |
| Total invalid | 42 | 52 | 42 | 53 |

Length takes precedence over SQLite errors. The original 42 zero-shot failures
had no standalone syntax, extra prose or token cutoff cases. SQLite reports
the first unresolved name. A nonexistent name may also indicate incorrect
qualification or a missing join. In the original zero-shot run, 28 invalid
queries had full schemas. The model tried filtering home_game by city without
joining park. Valid queries can still be wrong, as when it counted policies
instead of services.

Reproduce locally with `python -m queryforge.audit runs/base/*.jsonl runs/linked/*.jsonl`.
The shared ChatML roles were correctly paired. SFT demonstrations 4043 and 4399
used 164 additional prompt tokens on untrimmed inputs. The old budget rule
discarded every FK link in all 40 baseball examples in both modes. The new rule
compacts types only on overflow, favors connected tables and retains links between
selected tables. All 40 now have links, averaging 15.7 zero-shot and 12.3 two-shot.
The fix gained three and lost two correct zero-shot answers. The net change
of +0.9 percentage points has a paired 95% interval of -2.7 to +4.4.

## Reference tags after the fix

| Tag | n | Zero-shot accuracy (95% CI) | Two-shot accuracy (95% CI) |
|---|---:|---:|---:|
| Aggregate | 68 | 39.7% (27.9–51.5) | 29.4% (19.1–39.7) |
| Group | 35 | 34.3% (17.1–51.4) | 20.0% (8.6–34.3) |
| Join | 53 | 9.4% (1.9–18.9) | 7.5% (1.9–15.1) |
| Nested | 5 | 0% (0–0) | 0% (0–0) |
| Ordered | 23 | 39.1% (21.7–56.5) | 21.7% (4.3–39.1) |
| Set | 10 | 10% (0–30) | 20% (0–50) |
| Simple | 17 | 58.8% (35.3–82.4) | 41.2% (17.6–64.7) |

Tags overlap. Percentile intervals resample questions 2,000 times with seed 42.
Five nested misses always resample to zero. This gives no reliable population
bound. Question-level intervals ignore clustering. Baseball and documents
contribute 79 of 113 rows. Before substantial tuning, consider reserving
12–16 entire training databases balanced by schema size and query mix, then
rebuilding training rows and rerunning the baseline. This is a proposal only.
Latency includes final prompt tokenization and generation, excluding model
startup, prompt construction and grading. Other Mac work may affect timings.

Model SHA-256 `f44732b10856f1137245774806a1ba1d762cd4ae6bd559aabe9e6503cad0b466`.
See [setup and attribution](README.md).
