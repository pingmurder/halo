# Tenth Man: data generator v1

This directory holds the generator for Tenth Man's SFT data and a first sample. Tenth Man is the ft-inkling entry: an Inkling-2-Mini model that audits a coding agent's git diff against the spec the agent was given. Built 2026-12-02 for TENTHMAN-GEN-1 (room 15, seq 2829). It ran on CPU only, made no external calls, ran no model, and spent nothing.

| file | what it is |
|---|---|
| `gen_v1.py` | The generator. Python 3.10 stdlib plus the git CLI. Seeded and rerunnable. It only reads the source repos and never checks out or writes to them. |
| `sample_v1.jsonl` | 200 rows. md5 `0e75a65072ccd4db554f293f301a2101`. |
| `build_stats_v1.json` | Filter counters, mutation mix, and the snapshot of origin refs the sample was built from. |

To rebuild (about 1 minute):

```
python3 gen_v1.py --repo /path/to/training-repo --holdout /path/to/heldout-repo \
    --out sample_v1.jsonl --stats build_stats_v1.json      # seed 1729, n 200, effort high
```

Two runs gave byte-identical output (same md5). The output depends on the repo's origin refs. If those move (a fetch), the sample changes. `build_stats_v1.json` records the ref snapshot.

## Row schema

The brief's schema, plus some bookkeeping fields:

| field | meaning |
|---|---|
| `spec` | The intent the diff is audited against. |
| `spec_origin` | `commit`: the cleaned commit message. This is used only when the commit changed nothing but `.py` files and the message has at least 5 words, so the message never describes changes the diff doesn't show. `synthesized`: a numbered spec built from the criteria, used for every other row. |
| `diff` | Unified diff, Python files only, `-U3`. |
| `criteria` | 2 to 4 items of `{criterion, verdict}`, each verdict `MET`, `PARTIAL` or `MISSING`. |
| `effort` | `"high"` for every row (see Effort below). |
| `source_repo`, `source_commit` | Where the diff came from. |
| `diff_scope` | `commit` (the whole Python diff of the commit) or `file_subset` (one Python file from a commit too long to use whole; the spec is always synthesized for these). |
| `provenance` | `public-upstream` for every row. |
| `mutation` | `none` or the mutation type. |
| `mutation_target` | Index of the broken criterion. |
| `mutation_detail` | What changed, for humans. |
| `diff_lines` | Line count of the diff. |
| `est_tokens` | (spec + diff + criteria JSON) chars / 3.5. |

## Labeling scheme (by construction only)

1. **Units.** Hunks are grouped by (file, enclosing def/class). Up to 4 units with a checkable feature become criteria.
2. **Criterion text.** It comes from the original diff through one function, which doesn't know whether or how the row will be mutated. Each criterion names the most salient feature of its unit, in this priority:
   - an added def or class: "Defines function `f` in `p`."
   - an UPPER_CASE constant: "Sets `X` to `v` in `p`."
   - an if/elif/while comparison: "In `F` in `p`, adds or changes the check `...`."
   - a standalone call statement: "In `F` in `p`, calls `g(...)`."
   - otherwise the most statement-like added line, or a removed line.

   The location ("In `F`", "module level") comes from the AST of the real file at the anchored line: the post-image at the commit for added lines, the pre-image at the parent for removed lines. It does not come from git's `@@` context, which named the wrong function in 67 of 375 clauses in an earlier build. Where Python 3.10 can't parse the file, the location is just the path (2 criteria).

   Anchors are quoted verbatim and never truncated. Units whose only changes are comments or docstrings are not used as criteria.
3. **Positives.** The unmutated real diff. Every criterion is MET because each was derived from a change the diff contains.
4. **Negatives.** Exactly one mutation, applied to the hunks of one target criterion:

   | mutation | what it does | target verdict |
   |---|---|---|
   | `drop_hunk` | removes all hunks of the unit (the old code stays) | MISSING |
   | `delete_function` | removes an added def/class block and its decorators | MISSING |
   | `delete_call` | removes an added call statement (only where a sibling line keeps the block non-empty) | MISSING |
   | `change_constant` | changes the constant's value | MISSING |
   | `invert_condition` | `==` ↔ `!=` | MISSING |
   | `alter_boundary` | `<` ↔ `<=`, `>` ↔ `>=` | PARTIAL |

   Every other criterion stays MET.
5. **Checks every emitted row passed.**
   - The diff applies cleanly (`git apply`) to the parent blobs in a temp dir. This was re-run by an independent pass over all 200 rows: 0 failures.
   - Every touched file passes `ast.parse` after the patch is applied. A mutant is rejected if it doesn't parse where the original does.
   - The mutant differs from the original.
   - The target criterion's anchor is present in the original's added lines and gone or changed in the mutant.
   - Every other criterion's hunks are byte-identical and their anchors are still present.

## Source repos and holdout

**Survey.** I looked for `.git` directories at depth ≤3 under `/opt`, `/root/projects`, `/path/to/home` and `/root`, and counted non-merge commits that touch `.py`. Only two repos have more than 15:

- **halo-private** (`/path/to/training-repo`): about 277 Python commits. This is the training source.
- **An internal held-out repository**: 21 Python commits, 23 commits total. This is the held-out eval repo.

One other internal directory has no git history (it is a plain directory), so it can't be used.

**Training source: halo-private.** The generator reads only the public-upstream Halo history: commits reachable from `origin/*` but excluding `origin/work`, the private working branch. That leaves 270 commits scanned. Brian's private `work` commits are excluded by default (`--private-ref work`), and the sample contains 0 rows from them. Every row is tagged `provenance: public-upstream`, but that tag is inferred: it means "not on `origin/work` and not authored by the operator". I verified both conditions for every row. I did not verify each upstream branch against the public Halo repo, because that would need an external call. Halo is under the Halo License (Apache-2.0 plus supplemental terms). If the dataset is published, credit Halo, include the license, and name it in `builds_on`.

**Held out: an internal held-out repository.** It is a separate codebase and domain (a TV/movie download manager) with real, descriptive commit messages. The generator exits with an error if a `--repo` is or resolves to a `--holdout` path. The sample has 0 rows from it, and every row has `source_repo` = `halo-private`.

## Row stats (sample_v1.jsonl, seed 1729)

**Size and provenance**
- Rows: 200, from 175 distinct diff views, 149 distinct commits and 20 upstream authors.
- 0 rows come from the operator's commits.
- 25 views appear twice, once as a positive and once as a mutant. These pairs include the unmutated twin of every condition or constant negative (see below).

**Class balance**
- 100 rows are fully MET and 100 have at least one violation.
- Criterion verdicts: MET 532, MISSING 96, PARTIAL 4 (632 in total).
- The broken criterion sits at index 0, 1, 2 and 3 in 21, 42, 20 and 17 rows.

**Mutation mix (negatives)**

| mutation | rows |
|---|---|
| drop_hunk | 30 |
| delete_function | 29 |
| delete_call | 19 |
| invert_condition | 13 |
| change_constant | 5 |
| alter_boundary | 4 |

**Criteria per row:** 2 criteria in 55 rows, 3 in 58, 4 in 87.

**Criterion kind × verdict**

| kind | n | MET | PARTIAL | MISSING |
|---|---|---|---|---|
| def | 229 | 196 | – | 33 |
| class | 11 | 8 | – | 3 |
| const | 10 | 5 | – | 5 |
| cond | 38 | 21 | 4 | 13 |
| call | 83 | 58 | – | 25 |
| added line | 248 | 232 | – | 16 |
| removes | 13 | 12 | – | 1 |

Before the twin rule, const and cond criteria were violated 6 of 8 and 16 of 26 times. Now they sit at 5 of 10 and 17 of 38. That is still above the 16% base rate, but the kind of criterion alone no longer predicts the verdict.

**Spec origin and diff scope**

| | positives | negatives |
|---|---|---|
| spec origin `commit` | 18 | 27 |
| spec origin `synthesized` | 82 | 73 |
| diff scope `commit` | 41 | 59 |
| diff scope `file_subset` | 59 | 41 |

**Estimated tokens (chars/3.5)**
- min 267, p25 1,038, median 1,691, p75 2,478, p90 3,367, max 3,781, mean 1,803.
- No row is near the 7,500 cap.

| token range | rows |
|---|---|
| ≤500 | 10 |
| 500–1k | 39 |
| 1k–2k | 60 |
| 2k–3k | 59 |
| 3k–4k | 32 |

**Diff lines:** min 10, median 97, max 249.

**Filter counts (build_stats_v1.json)**

| filter | count |
|---|---|
| commits scanned | 270 |
| commits whose whole Python diff is over 250 lines | 144 |
| of those, bulk commits with >15 `.py` files (no per-file views) | 65 |
| per-file views over 250 lines | 49 |
| views with fewer than 2 checkable units | 313 |
| duplicate patches | 14 |
| secret-like matches | 0 |

**Independent checks** (a separate script, not the generator)
- All 200 rows apply to the parent blobs.
- All 100 positives match git's own `git show -U3` diff, hunk headers included apart from omitted `,1` counts. This confirms the header arithmetic.
- All 380 "In `F`" / "module level" location clauses match the AST's enclosing def or class for the anchored line.

## Effort

The pinned value is `effort: "high"` for every row (`--effort` overrides it). **This is unverified.** The Inkling docs in halo-private (`agent-docs/models/inkling2.md`) don't define an effort vocabulary. `low` / `medium` / `high` is Halo's environmental `reasoning_effort` vocabulary, taken from `examples/grpo/environmental/environmental-grpo-template.yaml`. Check the value against Inkling-2-Mini's chat template before training.

## Known weaknesses

1. **Single source repo.** All training rows come from one codebase (Halo internals), and 55% of criteria are about `tests/` files. Style and domain diversity is low. It's also public code that Inkling may have seen in pretraining.
2. **Thin holdout.** The internal held-out repository has 21 Python commits, so a future eval set will be small (maybe 40 to 80 rows with mutations). It is also the operator's personal project: before generating eval rows from it, scrub tracker and credential handling code. The generator's secret regex is a backstop, not a guarantee.
3. **Most specs are synthesized and restate the criteria (155 of 200).** On those rows the spec-to-criterion step is trivial. On commit-origin rows the criteria still come from the diff, not the message, and nobody has checked that each criterion is actually stated in the message. Commit-origin specs are also slightly skewed to negatives (27 vs 18).
4. **Criteria are diff-anchored and literal.** They name symbols and quote code, so many negatives can be caught by string matching (is `def f` still there?) rather than understanding intent. The data teaches "check each claim against the diff." It does not teach "spot behaviourally wrong code that still looks right."
5. **PARTIAL is rare (4 of 632 verdicts).** It only comes from `<`/`<=` boundary shifts. Constant and condition mutations are also thin (22 rows combined) because few diffs contain them.
6. **One violation per negative row.** There are no multi-violation rows, no rows where all criteria fail, and no "extra unrequested change" (scope-creep) cases. The output has no violation-flag field. The brief's schema has none, and the Tenth Man output format still needs to define one.
7. **Length and shape tells.** Positive median is 1,509 tokens with a mean of 3.0 criteria. Negative median is 2,023 tokens with a mean of 3.3 criteria. Negatives also lean whole-commit (59 vs 41 rows) and positives lean file-subset. This happens because views that admit a rare mutation go to negatives first and tend to be larger. The mutant broken criterion is index 1 in 42 of 100 negatives. Rebalance all of this before scaling up.
8. **No real spec/diff mismatch rows.** The brief's case of a real diff that doesn't contain its spec's change is avoided by construction (mixed-file commits get synthesized specs, comment-only units are dropped), not labelled. So the data has no natural MISSING examples, only mutated ones.
9. **The parse check is Python 3.10.** One positive (tm-v1-0074) touches a file with 3.12-only syntax that 3.10 can't parse. It was apply-checked and round-trip-checked only.
10. **Uncovered hunks.** Diffs with more than 4 units keep the 4 most salient units as criteria. The other hunks stay in the diff as changes the spec never mentions.
