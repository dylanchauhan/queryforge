# Base model on Spider validation

Qwen2.5-Coder-0.5B-Instruct, unadapted F16 GGUF, greedy CPU decoding on Apple Silicon. These are development results on 113 questions from four held-out training databases. Both frozen tests are still reserved for the final comparison.

| Mode | Correct | Accuracy (95% CI) | Valid | SQL timeouts | Mean | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot | 41/113 | 36.3% (27.4%–45.1%) | 62.8% | 0.0% | 1.01s | 0.93s | 1.86s |
| Two-shot | 34/113 | 30.1% (22.1%–38.1%) | 54.0% | 0.0% | 1.32s | 1.19s | 2.49s |

Two-shot minus zero-shot was -6.2 percentage points (paired 95% interval -14.2 to +0.9). Two demonstrations fixed 6 answers and lost 13 previously correct answers.

| Reference tag | Questions | Zero-shot (95% CI) | Two-shot (95% CI) |
|---|---:|---:|---:|
| aggregate | 68 | 38.2% (26.5%–50.0%) | 30.9% (19.1%–42.6%) |
| group | 35 | 34.3% (20.0%–51.4%) | 20.0% (8.6%–34.3%) |
| join | 53 | 9.4% (1.9%–17.0%) | 11.3% (3.8%–20.8%) |
| nested | 5 | 0.0% (0.0%–0.0%) | 0.0% (0.0%–0.0%) |
| ordered | 23 | 30.4% (13.0%–47.8%) | 26.1% (8.7%–43.5%) |
| set | 10 | 10.0% (0.0%–30.0%) | 10.0% (0.0%–30.0%) |
| simple | 17 | 58.8% (35.3%–82.4%) | 41.2% (17.6%–64.7%) |

Tags overlap. Percentile intervals use 2,000 question resamples with seed 42.
They do not account for database clustering. Five nested queries are too few
for a reliable estimate, especially when bootstrap intervals collapse to zero.
Valid means runnable under the grader. Latency includes tokenization of the final
prompt and generation, excluding model startup, prompt construction and grading.
The Mac performed other work during the run.

Both modes trimmed 40 long baseball schemas under a 1,024-token prompt limit.
Two-shot used SFT IDs 4043 and 4399, leaving less space for schema details.
Differences reflect both demonstrations and available schema context.
Generation was capped at 256 tokens. Model SHA-256 is
`f44732b10856f1137245774806a1ba1d762cd4ae6bd559aabe9e6503cad0b466`.

## Example errors

- Training ID 918 asked for a count of services. Both modes counted policies instead.
- ID 1289 asked for stadiums with no accidents. Zero-shot compared stadium IDs with game IDs directly, skipping the table linking them.
- ID 920 asked for customers without a loss notification. An inner join removed customers with no matching row before the NULL filter ran.

Reproduce with the [Mac instructions](README.md). See [Spider attribution and terms](README.md#licensing).
