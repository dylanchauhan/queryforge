# Spider validation • Qwen2.5-Coder-0.5B-Instruct

## Balanced validation • 300 questions

The [seeded split](README.md#reproducible-selection) reserves 15 Spider training
databases with 20 questions each. SFT uses 2,000 examples across 69 other
databases and GRPO has 1,500 across 56 more. Database and normalized question
intersections are empty. The frozen 200 Spider and 100 synthetic examples
were excluded from evaluation.

**The previous 113-question scores are not directly comparable.** All four
previous databases were replaced. The model weights stayed fixed. In particular,
the old sample had 53/113 joins versus 102/300 here.

Both runs used the same Mac CPU, llama.cpp F16 GGUF, linked ChatML prompt,
greedy decoding, 1,024 input tokens maximum and a 256-token output cap.
Two-shot kept SFT demonstrations 4043 and 4399. Scores count correct result
sets. Valid includes correct and executable-but-wrong SQL. All rates use
the full row denominator.

| Prompt | Correct | Execution | Valid SQL | Wrong but valid | Invalid | Timeouts | Question 95% CI | Database 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot | 145/300 | 48.3% | 191/300 (63.7%) | 46 | 109 | 0 | 42.7–54.3% | 41.0–55.7% |
| Two-shot | 145/300 | 48.3% | 190/300 (63.3%) | 45 | 110 | 0 | 43.0–54.3% | 41.3–54.3% |

Two-shot gained 22 correct answers and lost 22 relative to zero-shot.
The paired difference was 0.0 percentage points
(95% database interval -5.0 to +4.7). These demonstrations showed no clear
advantage. Zero-shot used less time on average (0.64 vs 0.88 seconds per
question). Neither mode needed schema trimming on this split.
The question bootstrap draws 2,000 resamples. The database bootstrap draws
10,000 resamples of 15 whole databases, retaining both prompts together.
Both use seed 42 and percentile endpoints. With only 15 selected schemas
these intervals describe sensitivity to sample composition.

### Invalid SQL

| First failure | Zero-shot | Two-shot |
|---|---:|---:|
| Unknown column or alias | 102 | 104 |
| Aggregate misuse | 3 | 3 |
| Ambiguous column | 1 | 0 |
| Reached 256 tokens | 1 | 0 |
| Unknown table | 1 | 2 |
| Syntax or execution | 1 | 1 |

Unknown columns or aliases account for 93.6% of invalid zero-shot
and 94.5% of invalid two-shot predictions.
The length cap takes precedence over SQLite errors. A missing join, invented
field or bad qualification can produce the same first error. Inspect schema
linking before changing hyperparameters. Validity alone misses the 46
executable zero-shot answers that returned incorrect results.

### Difficulty

Labels follow [Spider's evaluator](https://github.com/taoyds/spider/blob/master/evaluation.py)
on the gold annotations. All 7,000 training labels matched the reference
implementation. Scoring still uses QueryForge's SQLite grading contract.

| Difficulty | n | Zero correct | Zero valid | Two correct | Two valid |
|---|---:|---:|---:|---:|---:|
| easy | 71 | 55 (77.5%) | 62 (87.3%) | 56 (78.9%) | 64 (90.1%) |
| medium | 127 | 53 (41.7%) | 76 (59.8%) | 52 (40.9%) | 74 (58.3%) |
| hard | 62 | 27 (43.5%) | 36 (58.1%) | 27 (43.5%) | 36 (58.1%) |
| extra | 40 | 10 (25.0%) | 17 (42.5%) | 10 (25.0%) | 16 (40.0%) |

### Database

| Database | n | Zero correct | Zero valid | Two correct | Two valid |
|---|---:|---:|---:|---:|---:|
| aircraft | 20 | 8 (40.0%) | 10 (50.0%) | 9 (45.0%) | 13 (65.0%) |
| assets_maintenance | 20 | 4 (20.0%) | 7 (35.0%) | 3 (15.0%) | 7 (35.0%) |
| candidate_poll | 20 | 10 (50.0%) | 11 (55.0%) | 10 (50.0%) | 13 (65.0%) |
| cinema | 20 | 11 (55.0%) | 16 (80.0%) | 10 (50.0%) | 13 (65.0%) |
| customer_complaints | 20 | 8 (40.0%) | 14 (70.0%) | 10 (50.0%) | 16 (80.0%) |
| entertainment_awards | 20 | 14 (70.0%) | 16 (80.0%) | 11 (55.0%) | 12 (60.0%) |
| entrepreneur | 20 | 9 (45.0%) | 14 (70.0%) | 10 (50.0%) | 12 (60.0%) |
| product_catalog | 20 | 6 (30.0%) | 11 (55.0%) | 5 (25.0%) | 10 (50.0%) |
| protein_institute | 20 | 10 (50.0%) | 15 (75.0%) | 13 (65.0%) | 14 (70.0%) |
| race_track | 20 | 15 (75.0%) | 16 (80.0%) | 11 (55.0%) | 14 (70.0%) |
| school_player | 20 | 11 (55.0%) | 13 (65.0%) | 11 (55.0%) | 14 (70.0%) |
| scientist_1 | 20 | 7 (35.0%) | 9 (45.0%) | 10 (50.0%) | 12 (60.0%) |
| theme_gallery | 20 | 13 (65.0%) | 13 (65.0%) | 12 (60.0%) | 12 (60.0%) |
| train_station | 20 | 8 (40.0%) | 13 (65.0%) | 8 (40.0%) | 13 (65.0%) |
| wrestler | 20 | 11 (55.0%) | 13 (65.0%) | 12 (60.0%) | 15 (75.0%) |

Each database has equal weight. One answer moves a database score five
percentage points. Zero-shot ranges from 20% on assets_maintenance to
75% on race_track. Schema and question mix vary together.

### Overlapping reference tags

| Tag | n | Zero correct | Two correct |
|---|---:|---:|---:|
| aggregate | 135 | 65 (48.1%) | 68 (50.4%) |
| group | 79 | 27 (34.2%) | 29 (36.7%) |
| join | 102 | 22 (21.6%) | 20 (19.6%) |
| nested | 28 | 14 (50.0%) | 17 (60.7%) |
| ordered | 91 | 46 (50.5%) | 41 (45.1%) |
| set | 14 | 5 (35.7%) | 6 (42.9%) |
| simple | 48 | 28 (58.3%) | 28 (58.3%) |

There are 72 single-join and 30 multi-join references. Six questions
contain both joins and nesting. The 22/102 zero-shot join score makes this
a useful subgroup to inspect after SFT. Keep the Mac numbers separate from
the paired BF16 Transformers results below.

Reproduce after validation with `make baseline OUT=runs/expanded` using a
fresh output path, then run
`.venv/bin/python -m queryforge.audit --paired runs/expanded/validation-{zero,few}.jsonl`.
The same model hash is listed below.

## Historical four-database sample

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

### Why execution failed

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

Historical predictions require the archived 113-row split for auditing.
The shared ChatML roles were correctly paired. SFT demonstrations 4043 and 4399
used 164 additional prompt tokens on untrimmed inputs. The old budget rule
discarded every FK link in all 40 baseball examples in both modes. The new rule
compacts types only on overflow, favors connected tables and retains links between
selected tables. All 40 now have links, averaging 15.7 zero-shot and 12.3 two-shot.
The fix gained three and lost two correct zero-shot answers. The net change
of +0.9 percentage points has a paired 95% interval of -2.7 to +4.4.

### Reference tags after the fix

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
contribute 79 of 113 rows.
Latency includes final prompt tokenization and generation, excluding model
startup, prompt construction and grading. Other Mac work may affect timings.

Model SHA-256 `f44732b10856f1137245774806a1ba1d762cd4ae6bd559aabe9e6503cad0b466`.
See [setup and attribution](README.md).

## First paired RTX 4090 validation run

Run `qf-combined-20261231T214258Z` used Transformers 4.55.4, BF16, greedy
decoding and a 256-token limit. Each model saw the same 300 validation IDs.
The attention-only rank-16 adapter trained for one epoch on 2,000 Spider
examples in 250 updates (227.62 training seconds, 4.93 GiB peak allocated).

| Variant | Execution | Valid SQL | Joins (102) |
|---|---:|---:|---:|
| Base | 143/300 (47.7%) | 63.3% | 23 (22.5%) |
| Two-shot | 145/300 (48.3%) | 63.7% | 19 (18.6%) |
| SFT | 186/300 (62.0%) | 77.0% | 33 (32.4%) |

SFT fixed 64 base failures and lost 21 correct answers. Its question-bootstrap
95% interval was 56.3% to 67.7%. Questions share 15 schemas, so this interval
does not capture all uncertainty about generalization to new databases.

Replaying the 114 failures with scripts/analyze-sft.py found 67 missing-column
and two missing-table errors. Among 45 executable mismatches, one had the wrong
column count, 28 had different row counts, four matched unordered results after
a column permutation, and 12 had other value differences. These categories
describe outputs, not unique reasoning errors. Column order remains scored.
52 of 69 invalid predictions were on join questions. Frozen tests remain unevaluated.

### Where the improvement came from

Of the base model's misses, SFT repaired 43 invalid queries and 21 runnable
mismatches. Of the 143 base successes, 122 stayed correct. The other 21
split into 12 invalid queries and nine runnable mismatches. The net gain
was 43/300 (+14.3 percentage points). The audit marks these regressions
with `lost_vs_base` in sft-failures.jsonl.

Join questions account for 34% of validation but 75.4% of invalid outputs.
Invalidity was 52/102 (51.0%) on joins versus 17/198 (8.6%) elsewhere.
Multiple tables create more opportunities to pick a key from the wrong table,
bind a column to the wrong alias or omit a linking table. Complexity can
also differ across these groups. This association alone cannot isolate a cause.
All invalid outputs reference missing identifiers, so 12 of the 21 losses
show a schema-linking symptom. A valid identifier can still be wrong, but
the nine executable misses could also reflect filters, aggregation or order.
Inspect SQL before labeling those cases.

Keep execution rewards unchanged. Four invalid attempts tie at zero. A runnable
mistake (0.1) can beat invalid SQL without answering correctly. Track exact
successes (1), mixed groups and join coverage separately. Screening can
exclude the hardest joins. Recheck on all validation IDs after any approved
training, keeping frozen tests sealed.

### Ten-step GRPO pilot

Run qf-pilot-20270101T050202Z selected 17 of 32 prompts in 29.12 seconds.
Training took 24.72 seconds. Local replay confirmed 13 correct, 13 runnable
mismatches and 14 invalid outputs across 40 samples. Nine of ten groups
had unequal rewards. Mean reward was 0.3575. These sampled training outcomes
cannot estimate greedy validation accuracy.

### Full GRPO validation

Run `qf-grpo-20270101T053719Z` completed 150 steps. Screening retained
135/256 prompts. Rewards differed within 107/150 groups of four samples.
The 600 training samples included 313 correct, 133 wrong and 154 invalid.

| Same 300 validation questions | Correct | Accuracy | Valid SQL | Correct on 102 joins |
|---|---:|---:|---:|---:|
| Base | 143 | 47.67% | 63.3% | 23 |
| Two-shot | 145 | 48.33% | 63.7% | 19 |
| SFT | 186 | 62.00% | 77.0% | 33 |
| SFT + GRPO | 187 | 62.33% | 78.0% | 32 |

Both trained models answered 182 correctly and missed 109. GRPO fixed
two invalid and three wrong answers but lost four to runnable errors.
The net gain of 0.33 percentage points has a paired 95% bootstrap interval
of −1.00 to +1.67 points (20,000 draws of 15 whole databases with
replacement, seed 42). Ten databases had unchanged totals, three gained
one and two lost one. This single run gives no convincing evidence of
improvement over SFT. Keep SFT as the reference and inspect the nine
changed correctness outcomes before spending more. Frozen tests remain sealed.

#### Nine changes in correctness

IDs omit the spider-train prefix. SQL below comes from the paired prediction files.

| ID | Change | Why the result changed |
|---|---|---|
| 1681 | Loss | The artist's joining year replaced the exhibition year. These record different events. |
| 1673 | Gain | SFT asked exhibition for a missing name and ranked attendance. GRPO joins artist and filters above-average ticket prices. |
| 1877 | Gain | An inner join drops wrestlers without elimination records. GRPO excludes listed IDs instead of looking for the string None. |
| 6620 | Loss | The extra inner NOT excludes trains serving non-London stations instead of those serving London. |
| 1923 | Loss | GRPO counts building rows and tests years as tallest. It dropped the institution join and founding date. |
| 4610 | Gain | The category describes the artwork. GRPO joins artwork and checks its type instead of the nomination result. |
| 6485 | Loss | GRPO searches the scientist ID for Smith. It dropped the join that supplies the scientist's name. |
| 6474 | Gain | The assignment table calls its scientist key scientist. SFT referenced ssn, which belongs to the scientist table. |
| 1952 | Gain | SFT picked one overall maximum. GRPO groups by film and takes each film's highest price. |

<details>
<summary>1681 · Loss · Show all artist names who didn't have an exhibition in 2004.</summary>

~~~sql
-- SFT
SELECT Name FROM artist EXCEPT SELECT T1.Name FROM artist AS T1 JOIN exhibition AS T2 ON T1.Artist_ID  =  T2.Artist_ID WHERE T2.Year  =  2004

-- SFT + GRPO
SELECT name FROM artist EXCEPT SELECT name FROM artist WHERE year_join  =  2004
~~~

The artist's joining year replaced the exhibition year. These record different events.
</details>

<details>
<summary>1673 · Gain · What is the theme and artist name for the exhibition with a ticket price higher than the average?</summary>

~~~sql
-- SFT
SELECT T1.theme ,  T1.name FROM exhibition AS T1 JOIN exhibition_record AS T2 ON T1.exhibition_id  =  T2.exhibition_id GROUP BY T1.theme ORDER BY avg(T2.attendance) DESC LIMIT 1

-- SFT + GRPO
SELECT T1.theme ,  T2.name FROM exhibition AS T1 JOIN artist AS T2 ON T1.artist_id  =  T2.artist_id WHERE T1.ticket_price  >  (SELECT avg(ticket_price) FROM exhibition)
~~~

SFT asked exhibition for a missing name and ranked attendance. GRPO joins artist and filters above-average ticket prices.
</details>

<details>
<summary>1877 · Gain · What are the names of wrestlers who have never been eliminated?</summary>

~~~sql
-- SFT
SELECT T1.name FROM wrestler AS T1 JOIN elimination AS T2 ON T1.wrestler_id  =  T2.wrestler_id WHERE T2.eliminated_by  =  "None"

-- SFT + GRPO
SELECT Name FROM wrestler WHERE Wrestler_ID NOT IN (SELECT Wrestler_ID FROM Elimination)
~~~

An inner join drops wrestlers without elimination records. GRPO excludes listed IDs instead of looking for the string None.
</details>

<details>
<summary>6620 · Loss · Find the names of the trains that do not pass any station located in London.</summary>

~~~sql
-- SFT
SELECT Name FROM train WHERE Train_ID NOT IN (SELECT Train_ID FROM train_station WHERE Station_ID IN (SELECT Station_ID FROM station WHERE Location  =  "London"))

-- SFT + GRPO
SELECT Name FROM train WHERE Train_ID NOT IN (SELECT Train_ID FROM train_station WHERE Station_ID NOT IN (SELECT Station_ID FROM station WHERE Location  =  "London"))
~~~

The extra inner NOT excludes trains serving non-London stations instead of those serving London.
</details>

<details>
<summary>1923 · Loss · Show the names and heights of buildings with at least two institutions founded after 1880.</summary>

~~~sql
-- SFT
SELECT T1.Name ,  T1.Height_feet FROM building AS T1 JOIN institution AS T2 ON T1.building_id  =  T2.building_id WHERE T2.Founded  >  1880 GROUP BY T1.building_id HAVING count(*)  >=  2

-- SFT + GRPO
SELECT Name ,  Height_feet FROM building WHERE Years_as_tallest  >  1880 GROUP BY Name HAVING count(*)  >=  2
~~~

GRPO counts building rows and tests years as tallest. It dropped the institution join and founding date.
</details>

<details>
<summary>4610 · Gain · Show the names of festivals that have nominated artworks of type "Program Talent Show".</summary>

~~~sql
-- SFT
SELECT T1.Festival_Name FROM festival_detail AS T1 JOIN nomination AS T2 ON T1.Festival_ID  =  T2.Festival_ID WHERE T2.Result  =  "Program Talent Show"

-- SFT + GRPO
SELECT T1.Festival_Name FROM festival_detail AS T1 JOIN nomination AS T2 ON T1.Festival_ID  =  T2.Festival_ID JOIN artwork AS T3 ON T2.Artwork_ID  =  T3.Artwork_ID WHERE T3.Type  =  "Program Talent Show"
~~~

The category describes the artwork. GRPO joins artwork and checks its type instead of the nomination result.
</details>

<details>
<summary>6485 · Loss · Find the name of the project for which a scientist whose name contains ‘Smith’ is assigned to.</summary>

~~~sql
-- SFT
SELECT T1.name FROM projects AS T1 JOIN assignedto AS T2 ON T1.code  =  T2.project JOIN scientists AS T3 ON T2.scientist  =  T3.ssn WHERE T3.name LIKE '%Smith%'

-- SFT + GRPO
SELECT T1.name FROM projects AS T1 JOIN assignedto AS T2 ON T1.code  =  T2.project WHERE T2.scientist  LIKE '%Smith%'
~~~

GRPO searches the scientist ID for Smith. It dropped the join that supplies the scientist's name.
</details>

<details>
<summary>6474 · Gain · Count the number of different scientists assigned to any project.</summary>

~~~sql
-- SFT
SELECT count(DISTINCT ssn) FROM assignedto

-- SFT + GRPO
SELECT count(DISTINCT scientist) FROM assignedto
~~~

The assignment table calls its scientist key scientist. SFT referenced ssn, which belongs to the scientist table.
</details>

<details>
<summary>1952 · Gain · Give me the title and highest price for each film.</summary>

~~~sql
-- SFT
SELECT T1.Title ,  T2.Price FROM film AS T1 JOIN schedule AS T2 ON T1.Film_ID  =  T2.Film_ID ORDER BY T2.Price DESC LIMIT 1

-- SFT + GRPO
SELECT T1.Title ,  max(T2.Price) FROM film AS T1 JOIN schedule AS T2 ON T1.Film_ID  =  T2.Film_ID GROUP BY T1.Film_ID
~~~

SFT picked one overall maximum. GRPO groups by film and takes each film's highest price.
</details>

#### Invalid SQL and reward audit

Local replay reproduced all 600 paired validation statuses (300 per model).

| SQLite error or subset | SFT | SFT + GRPO |
|---|---:|---:|
| Missing column | 67 | 64 |
| Missing table | 2 | 2 |
| Other invalid | 0 | 0 |
| Total invalid | 69 | 66 |
| Of those, gold query uses a join | 52 | 51 |

All 66 invalid GRPO predictions were already invalid under SFT. Of three
repairs, two became correct and one ran but returned the wrong result.
Joins require resolving names across tables and aliases. Their 51 invalid
answers in 102 questions versus 15 in 198 others point to schema grounding
as a priority. More complex questions can also require more joins.

Regrading every training sample against its original database(s) reproduced
all 600 statuses and rewards. We scanned for SELECT stars, simple constant
or self-equality predicates and missing FROM clauses, and checked empty
results across all required populations. We reviewed flagged SQL against
the question and reference. One SELECT * (1529) and one redundant
self-comparison (synthetic-03-19) each earned only 0.1. Neither shows
a successful full-credit shortcut. Pattern checks cannot exclude all tautologies.

Of 47 runnable completions empty on all populations, 29 scored 0.1 and
18 scored 1 across six prompts (14 Spider samples, four synthetic).
Some legitimately matched the reference. At least four were false positives:

- 5179 returned bandmate IDs instead of stage positions.
- 3849 counted repeated author names without checking students.
- 5225 guessed song IDs 1 and 5 in separate answers to the same title question.

All four matched empty gold results. This exposes accidental reward leakage
from the database contents. It does not establish deliberate exploitation
or estimate all semantic errors. Synthetic examples require both populations.

#### Why the small change?

After whitespace normalization, 272/300 outputs were identical. Only nine
changed correctness. Execution rewards were coarse (1 correct, 0.1 runnable
but wrong, 0 invalid). A nearly correct join and an unrelated runnable
query can tie. Of 150 groups, 43 had no reward contrast. The remaining
107 offered comparisons, sometimes misleading ones. Only 135 distinct
prompts, 150 updates at 5e-6 and rank-16 LoRA could limit adaptation.
SFT may already cover common patterns, but 66 unresolved invalids argue
against assuming saturation. One run cannot isolate the cause. The paired
interval spans zero and does not capture training-seed variability.

### Training diagnostics

Offline replay of qf-grpo-20270101T053719Z checked 1,024 screening
responses and 600 training responses. Reproduce with
`.venv/bin/python scripts/diagnose-grpo.py runs/qf-grpo-20270101T053719Z`.
These window means span different prompts, so reward trends are descriptive.

| Steps | Reward | Within-group SD | KL | Gradient norm | Unique raw strings / 4 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| 1–50 | .5875 | .319 | .000292 | .863 | 3.46 | 32.33 |
| 51–100 | .5175 | .342 | .000526 | 1.011 | 3.60 | 33.94 |
| 101–150 | .5265 | .335 | .000652 | .954 | 3.56 | 34.58 |

Gradients persisted and sampled text stayed diverse. KL rose modestly.
Of 150 groups, 99 contrasted success with failure, eight contrasted only
wrong and invalid, and 43 tied. Rewards did not rise consistently. There
is little evidence here for generation collapse or a stalled optimizer.

Across the 96 saved module pairs per adapter, the combined Frobenius norm
of the unmerged updates (square root of summed squared norms of alpha/r
times B times A) was 0.0493 for GRPO versus 2.4521 for SFT. All GRPO
updates were nonzero. This measures parameter movement before BF16 merging,
not relative accuracy or proof of an optimal learning rate.

The training-only filter retains 128 of 135 previously selected prompts.
Seven had empty reference results on every supplied population. Their 28
historical completions included 18 full rewards, six partial and four zero.
Filtering removes the opportunity for those accidental matches, including
the four known false positives, at the expense of legitimate empty answers.
The training order and new generations would change. This replay cannot
predict a validation gain. Evaluation still counts legitimate empty results.

### Exploratory execution fallback (validation only)

Replay with `.venv/bin/python scripts/replay-fallback.py runs/qf-grpo-20270101T053719Z`.
Use the first SQL that parses and executes under the bounded read-only grader,
trying GRPO, original zero-shot, then original two-shot. Keep runnable empty
results. Only after selection compare against gold. If none run, keep the
original failure.

| Stage | Newly executable | Newly correct | Cumulative correct |
|---|---:|---:|---:|
| GRPO | 234 | 187 | 187/300 |
| Base fallback | 16 | 11 | 198/300 |
| Two-shot fallback | 6 | 3 | 201/300 |

This policy achieved 67.00% accuracy and 85.33% validity on cached outputs.
It would request 66 base and 50 two-shot retries. It cannot fix runnable
wrong answers. Live latency and adapter switching costs are unmeasured.
We chose this policy after inspecting validation failures, so this is a
post-hoc system result, not a new GRPO score or a held-out performance claim.
It does not change the proposed three-model frozen evaluation.

### Filter-only comparison

Run qf-grpo-20270102T060343Z retained 128/256 prompts (previously 135).
Local replay confirmed no all-empty target reached training. Reward contrast
rose from 107 to 114 of 150 groups. Validation accuracy moved from 187 to
188/300 and valid SQL from 234 to 236/300. Five gains and four losses
give +0.33 percentage points (paired 95% interval −1.33 to +2.33 using
20,000 whole-database bootstrap draws, seed 42). No clear accuracy gain.
The cached fallback reached 199/300 versus 201/300 before filtering.
This single seed cannot isolate the effect of changed training order.

## Final learning rate experiment

Run qf-grpo-20270102T074448Z completed 150 updates at 1e-5 with the
empty-reference filter enabled. Only the rate changed versus v2. The
[selection rule](docs/grpo-final-rule.md) was recorded before results.

| Model | Correct / 300 | Valid / 300 | Correct joins / 102 |
|---|---:|---:|---:|
| SFT | 186 | 231 | 33 |
| v1 | 187 | 234 | 32 |
| v2 | 188 | 236 | 31 |
| v3 | 194 | 239 | 34 |

| v3 versus | Gains | Losses | Accuracy difference | Paired 95% interval |
|---|---:|---:|---:|---:|
| SFT | 10 | 2 | +2.67 pp | +1.00 to +5.00 pp |
| v1 | 9 | 2 | +2.33 pp | +0.33 to +4.67 pp |

The SFT interval excludes zero, so v3 is locked. The second comparison
is descriptive. We paired IDs and prompts and resampled 15 databases
20,000 times. These intervals describe validation variability for this seed.
Earlier decisions used validation, so selection bias remains possible.

The Frobenius norm across 96 effective LoRA updates (2 times B times A)
rose from 0.0493 in v1 and 0.0540 in v2 to 0.0987. Larger parameter changes
coincided with more correct answers, but joins improved by just one over
SFT. All 61 invalid v3 queries referenced missing columns.

### Reward audit across three runs

I replayed all 1,024 v3 screening generations and 600 training completions
against the training databases. The saved scores matched. All 128 selected
questions had a nonempty reference on at least one population. Of 600 attempts,
312 matched, 118 ran but missed and 170 were invalid. The 27 runnable queries
returning no rows across all populations earned only 0.1. One wildcard and
one self-comparison flag were invalid. Reward varied in 102/150 groups
(v1 107, v2 114). Larger updates cannot supply a ranking when all four tie.

A spot check of six randomly sampled full-credit answers (seed 42) revealed
an Artist10 → artist_id = 10 shortcut. I then flagged synthetic matches where
the reference joins, the answer omits JOIN and a literal equality on an
`_id` column uses a numeric suffix from the question. These are repeated
generations, not independent questions.

| Run | Flagged / full-credit synthetic | Distinct flagged prompts |
|---|---:|---:|
| v1 | 71/135 | 27 |
| v2 | 75/134 | 26 |
| v3 | 83/129 | 28 |

For synthetic-02-35, all eight flagged answers inferred team_id = 8 from
Team8. One sampled query matched on both populations. Swapping the names
Team1 and Team8 on separate in-memory copies made it fail on both while
the reference still looked up the team by name. This establishes a real
reward loophole missed by the earlier empty-result and wildcard checks.
The flag alone cannot establish that every match was spurious, that the
model intentionally exploited it or that the rate caused it. No original
database, reward or test sample was changed.
