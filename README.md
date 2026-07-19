# pangram-fit

A shell-first primitive that treats an AI-text detector as a **fitness function**
for rewriting, and runs every rewrite through a deterministic **claims-diff**: an
inspectable fabrication gate that flags factual claim candidates present in the
rewrite but absent from the source. It embeds no model. The calling agent (Claude
Code or Codex) is the rewriter; this package is its scorer and its fabrication
gate. The gate is heuristic and tuned to over-flag rather than under-flag, with
known residual gaps documented in [Limitations](#limitations).

The loop:

```
   you rewrite  -->  claims-diff (free gate)  -->  score (paid fitness)
      ^                     | flags new claims          |
      +---------------------+---------------------------+
                  iterate on real, grounded edits only
```

## Why it works this way

Most "humanizer" tools optimize a single number and happily invent biography to
get there. That is the failure mode this design refuses. Two ideas keep it honest:

1. **Detector as fitness function, not oracle.** A low Pangram score is
   *necessary, not sufficient*. It means "reads less like AI," not "is true" and
   not "is good." The score guides edits; it never authorizes them.
2. **Claims-diff as a fabrication gate tuned to over-flag.** Before a rewrite is
   accepted, the source text is used as its own allowlist. The gate extracts
   candidate claims from the rewrite (proper nouns, numbers, dates, quantities,
   URLs, handles, locations, and first-person episodic predicates) and marks each
   as supported or unsupported against a normalized view of the source (or an
   optional `--facts` file). Any unsupported claim sets `truth_required` and the
   step exits non-zero. There is no separate "maybe" state: a claim the gate
   cannot match to the source is treated as unsupported, so uncertainty flags
   rather than passes.

The detector is the fitness function, the claims-diff is the constraint, and the
agent is the optimizer. The one unforgivable move is fabricating to pass the score.

## Install

Zero runtime dependencies (Python standard library only, `urllib` rather than
`requests`), which keeps it runnable inside restricted sandboxes.

```bash
# clone, then from the repo root:
uv run pangram-fit version

# run the test suite (pytest is an optional dependency):
uv run --extra test pytest -q
```

Requires Python 3.9 or newer. Without `uv`, a plain `pip install -e .` works too.

## Quickstart

Scoring calls the Pangram Labs `/v3` API and needs a key (see Limitations). The
free gates below need no key and make no network calls.

```bash
# free: mechanical AI-tell hints (advisory only, never a verdict)
echo "In today's fast-paced world, we leverage synergy." | uv run pangram-fit lint -

# free: does the rewrite invent any fact the source lacks?
# (claims-diff reads two files: --prev is the source, --revised is the rewrite)
printf 'I worked at a bakery in Chicago.'              > prev.txt
printf 'I ran a famous bakery in Paris for ten years.' > revised.txt
uv run pangram-fit claims-diff --prev prev.txt --revised revised.txt
# -> truth_required: true  (new place, new duration) and exit code 6

# paid: the fitness score (needs PANGRAM_API_KEY)
echo "your text here" | uv run pangram-fit score -
```

Every subcommand that does work emits exactly one JSON object on stdout and
returns a documented exit code.

## Exit-code contract

| code | name | meaning |
|---|---|---|
| 0 | OK | success |
| 2 | BAD_USAGE | invalid arguments or input |
| 3 | AUTH | 401 or insufficient API credits |
| 4 | TRANSPORT | network failure, 5xx, or timeout |
| 5 | UNVERIFIED_SCHEMA | live API response missing required fields |
| 6 | TRUTH_REQUIRED | claims-diff found unsupported new claims |

The single deliberate exception to the one-JSON-object rule is `--help` / `-h`
(and the bare or invalid-subcommand argparse usage error), which prints argparse
text rather than a JSON envelope. Every data path still emits one envelope, and a
test asserts it. Machine callers should never pass `--help`.

## The claims-diff gate and its accepted residuals

The truth gate is heuristic on purpose: standard library `re` only, no NER
library and no embedded LLM. It extracts net-new proper nouns, numbers, dates,
quantities, locations, URLs/handles, and first-person episodic predicates from the
rewrite, then checks each against a normalized containment view of the source
(case and whitespace insensitive, numbers compared by value).

That gate was hardened iteratively through adversarial red-teaming: each round
added a case that had slipped through, then the fix that closed it. The remaining
known gaps are documented in `src/pangram_fit/claims_diff.py` (see the
`ACCEPTED RESIDUALS` block) as **accepted residuals**, and every one of them is
either:

- **fail-closed** (a safe false positive that over-flags rather than under-flags),
  for example a cross-hyphenation mismatch (`co-founded` vs `cofounded`) or an
  honest nominal de-glaze that the frame layer does not yet cover, or
- **contrived or out-of-subsystem**, for example a fabrication split across two
  sentences, which is beyond a clause-local gate and is tracked as a detector
  coverage gap rather than papered over.

The design choice throughout: when the analysis is uncertain, flag. A blocked
honest edit costs the agent one retry; a passed fabrication costs the reader their
trust. The residual list is checked in with the code so the tradeoffs are auditable
rather than implied.

## Limitations

Stated plainly, because the honest framing is the whole point:

- **Scoring needs a Pangram Labs API key** (`PANGRAM_API_KEY`, or the macOS
  Keychain service `pangram-fit`). Each `score` or `segments` call spends one
  credit. The `lint` and `claims-diff` gates are free and offline; the detector
  score is not.
- **The linter is advisory, not a verdict.** Its rules are mechanical AI-tell
  heuristics. Each hint ships with `gradient_trusted=false` until the offline eval
  harness proves, on a real labeled corpus, that the rule's density actually
  correlates with a higher AI score. Passing `lint` says "no known tells," not
  "reads as human." Only a real `score` supports a human/AI verdict.
- **The claims-diff detector is heuristic.** It is object-blind and
  embedding-blind by design, so a contiguous verb-object swap inside reported
  speech can be a false negative. These are documented, not hidden.
- **Detector windowing is coarse.** Text under roughly 160 words tends to return a
  single global score with no per-region localization, so the optimizer cannot
  rely on segment-level gradients for short and medium copy.
- **Keychain fallback is macOS-only.** On other platforms, provide the key via the
  environment variable.
- The Pangram schema captured in `SCHEMA.md` was verified against live `/v3`
  responses on the dates noted there; the parser tolerates version drift but the
  API can change.

## Layout

```
src/pangram_fit/   core package (parser, client, linter, claims-diff, ledger, eval, cli)
tests/             offline pytest suite + captured API-response fixtures
scripts/           corpus-building utilities (for the optional personal-style workflow)
skill/             the agent-facing SKILL.md that drives the rewrite loop
CONTRACT.md        frozen module-interface contract
SCHEMA.md          verified Pangram /v3 response schema and empirical findings
```

## License

MIT. See [LICENSE](LICENSE).
