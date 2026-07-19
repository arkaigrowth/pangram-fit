---
name: pangram-fit
description: >-
  Score text for AI-detectability (Pangram Labs /v3) and gate authenticity
  rewrites against fabrication. Use when asked to humanize / de-AI text, lower an
  AI-detection score, or rewrite text while proving no facts were invented. A
  shell-first CLI with no embedded LLM, YOU are the rewriter; the detector is the
  fitness function and a deterministic claims-diff is the truth gate. Works in both
  Claude Code and Codex.
---

# pangram-fit

A portable primitive that measures how AI-detectable text is (via the Pangram Labs
`/v3` API) and **flags factual claim candidates in your rewrite that are absent from
the source**. It embeds no
model. The loop is:

```
        you rewrite  ──►  claims-diff (free truth-gate)  ──►  score (paid fitness)
           ▲                      │ flags new claims              │
           └──────────────────────┴───────────────────────────────┘
                       iterate on real, grounded edits only
```

**Mental model:** the detector is the *fitness function*, `claims-diff` is the
*constraint*, and you (the agent) are the *optimizer*. A low Pangram score is
**necessary, not sufficient**, it means "reads less like AI," not "is true" or
"is good." Never fabricate to pass the score; that is the one unforgivable move.

**No verdict without a score.** `lint` and `claims-diff` are gates, not judges.
Passing them means "no known tells / no fabricated claims", it says NOTHING about
how the text reads to the detector; Pangram routinely flags text that lints clean.
Never conclude a draft "reads as human", "passes", or "is fine" from free gates
alone. Only an authoritative `score` (or `segments`) result supports a human/AI
verdict. If you cannot score (sandbox, missing key), label the candidate
**UNSCORED** and hand it back to the parent session, do not editorialize its
detectability.

---

## Invocation

The CLI is at `~/AI/pangram-fit`. Zero-install form (works anywhere Python 3.9+ is):

```bash
PF=~/AI/pangram-fit
PYTHONPATH=$PF/src python3 -m pangram_fit.cli <subcommand> [args]
```

If installed (`uv tool install ~/AI/pangram-fit` or `pipx install ~/AI/pangram-fit`)
the console script is just `pangram-fit <subcommand>`. Fallback if not on PATH:
`uv run --project ~/AI/pangram-fit pangram-fit <subcommand>`.

**stdin is the primary input.** Pass text on stdin with a trailing `-`:

```bash
printf '%s' "$TEXT" | PYTHONPATH=$PF/src python3 -m pangram_fit.cli lint -
```

`--text "..."` exists for tiny inline examples only, it leaks to shell/process logs
and breaks on multiline. Prefer stdin. Every payload is one JSON object stamped
`"schema":"pangram-fit/1"`. `--help`/`-h` is the only non-JSON output.

**Run `envcheck` first** (free, no network calls beyond a TCP reachability probe):

```bash
PYTHONPATH=$PF/src python3 -m pangram_fit.cli envcheck
# {"ok":true,"on_path":false,"key_present":true,"key_source":"keychain"
#  "keychain_service":"pangram-fit","keychain_status":"found"
#  "endpoint":"https://text.api.pangram.com/v3","network_reachable":true
#  "paid_ready":true,"paid_blockers":[],"writable_log_dir":true
#  "schema_cache":"absent","version":"0.1.0"}
```

Key loading is env-first, then macOS Keychain fallback:

1. If `PANGRAM_API_KEY` is set, the CLI uses it and reports `key_source:"env"`.
2. If env is empty on macOS, the CLI checks Keychain service `pangram-fit` and
   reports `key_source:"keychain"` when found.
3. If both are missing, `key_present:false`; set the env var for that command or
   add the Keychain generic password. **Never write the key into the repo, skill
   command args, or ledger.**

**Subagent / sandbox rule:** if `envcheck` returns `paid_ready:false`, do not say
"Pangram is unavailable" as a final conclusion unless you have tried the right
execution surface. Free gates (`lint`, `claims-diff`, `step` without `--score`)
are still useful. For paid `score`/`segments`, either:

- rerun the exact command with local approval / outside the sandbox so Keychain
  and network are available; or
- if you are a subagent that cannot obtain that access, return the lint +
  claims-diff result and explicitly ask the parent session to run the paid score.

Treat `paid_blockers:["api_key","network"]` inside Codex as a sandbox/access
signal until an approved/local `envcheck` confirms the key is genuinely missing.

---

## Subcommands

| Command | Cost | Network | Purpose |
|---|---|---|---|
| `lint -` | free | no | Advisory style hints (AI "tells"). **Not a score**, not a trusted gradient. |
| `claims-diff --prev P --revised R [--facts F]` | free | no | **The truth gate.** Reports facts in the revised text absent from the source. |
| `step - --prev P [--score ...]` | free unless `--score` | only with `--score` | One combined verdict: lint + claims-diff (+ optional paid score) + cumulative budget. |
| `envcheck` | free | TCP probe | PATH / key / network / writable-log / schema-cache report. |
| `version` | free | no | Package version. |
| `score -` | **1 credit** | yes | Pangram `/v3` score (raw fields + `experimental_score`). The authoritative signal. |
| `segments - [--samples N]` | **1+N credits** | yes | Windowed score + offending windows + jitter `noise_band`. |
| `calibrate --samples-dir D` | paid | yes | Score real human samples to set an acceptance target. Needs min-N. |
| `eval --corpus-dir D` | **1/sample** | yes | Validate which linter rules predict the Pangram score (§6.5); writes `rules_validated.json`. Needs a real human/AI corpus (see `eval_corpus/README.md`). |
| `schema-probe` / `auth-probe` | 1 credit | yes | Validate live `/v3` shape / key validity. |

Free, offline subcommands (`lint`, `claims-diff`, `envcheck`, `version`, and
`step` without `--score`) never touch the network. **Spend credits deliberately:**
gate with the free `claims-diff` *before* you ever pay to `score`.

---

## The protocol (candidate comparison, not a blind loop)

This is the V1 workflow. It is **comparison**, not iterative gradient descent
re-scoring near-identical text measures API jitter, not real improvement.

0. **Check the surface first.** Run `envcheck` before anything paid and confirm
   `paid_ready:true` (key + network), so a later `score` can't fail silently and
   get mistaken for a clean draft. If `paid_ready:false`, follow the sandbox rule
   under "Invocation", free gates are fine, but do not reach a detectability
   verdict without a real score.
1. **Read the line.** `lint -` for advisory hints; for long text, `segments -` to
   find the offending windows. Treat hints as hygiene suggestions, not truth.
2. **Generate 2-3 grounded alternatives.** Re-see the bland line and say a *truer
   more particular, still-true* thing. Source your specifics from the original text
   (and `--facts` if provided). **Never synonym-swap and never invent**, the goal
   is genuine specificity, which is the only thing that durably lowers the score.
3. **Gate every candidate with `claims-diff`** against the source. Any candidate
   that is `truth_required:true` for a *genuinely new* fact is disqualified (see
   "Reading truth_required" below, not every flag is a real fabrication).
4. **Score the survivors** (`score -`), and keep a candidate over the original
   **only if its score delta exceeds the noise band**, a tiny noisy improvement is
   not real. Otherwise keep the original.
5. **Stop honestly.** If nothing beats the original beyond noise, say so. Surface
   the bland span to the human. Never escalate to fabrication to force a win.

`step` bundles 1+3(+4) into a single call with cumulative budget enforcement
useful when you want one verdict and credit accounting via `--run-id`/`--ledger`.

---

## Reading `truth_required` (important, the gate is deliberately conservative)

`claims-diff` and `step` exit **6** and set `truth_required:true` when the revised
text contains a fact (entity / number / date / quantity / place / first-person
episodic claim) not found in the source. Example, a fabricated quantity:

```bash
PYTHONPATH=$PF/src python3 -m pangram_fit.cli claims-diff --prev prev.txt --revised rev.txt
# prev: "We work with a few coffee farms in the region."
# rev:  "We work with 11 coffee farms in the region."
# {"ok":true,"truth_required":true,"new_claims":[
#    {"text":"11 coffee farms","type":"QUANTITY","in_source":false,"spans":[[13,28]]}, ...]}
# exit code 6
```

**Do not blindly discard a candidate on exit 6.** The gate is biased toward false
positives (it would rather over-flag than let a fabrication through, the safe
direction for a truth gate). Inspect each entry in `new_claims` where
`in_source:false`:

- **Real new fact** (a number, name, date, place, or claim genuinely absent from
  the source) → this is a true fabrication block. Re-ground it (restore the
  source's actual fact) or drop the claim. **This is the gate doing its job.**
- **Paraphrase artifact** → some flags are not fabrications:
  - A `FIRST_PERSON_EPISODIC` phrase like `"I work with"` can flag `in_source:false`
    even when the source asserts the same thing (`"I am thrilled to work with…"`)
    because the claim is matched as a contiguous phrase and de-glazing changed the
    subject-verb adjacency. If the underlying predicate is in the source, keep the
    literal predicate wording or accept it as a known conservative flag.
  - A `QUANTITY`/`LOCATION` span that absorbed a trailing adverb (`"a few farms
    nearby"`, `"Paris quickly"`) can flag when the real noun/place *is* in source.
- **`--facts`** (optional JSON allowlist) suppresses flags for caller-approved
  facts not present in the source text. The source text is always its own allowlist.

Rule of thumb: trust exit 6 for **new entities, numbers, and dates**; sanity-check
it for **episodic predicates and adverb-trailed spans**. When unsure, prefer the
grounded wording, a slightly more conservative rewrite is always safe.

---

## Exit codes

| Code | Meaning | Agent action |
|---|---|---|
| 0 | OK | Proceed. |
| 2 | Bad usage | Fix the command/arguments. |
| 3 | Auth / credits (HTTP 401/402) | Key invalid or out of credits, stop, report to human. |
| 4 | Transport / server (429/5xx) | Retry later; do not loop. |
| 5 | Unverified schema | Run `schema-probe`; the live `/v3` shape drifted. |
| 6 | `truth_required` | A fabrication was flagged, see "Reading truth_required". |

Errors are JSON: `{"ok":false,"error":{"code":N,"name":"...","message":"..."}}`.

---

## Cost & privacy discipline

- **Free first:** `lint`, `claims-diff`, `step` (no `--score`), `envcheck` cost
  nothing. Always gate with `claims-diff` before paying to `score`.
- **1 credit per `score`**; `segments --samples N` costs `1+N`. Budget with
  `step --max-credits`/`--max-iters` (enforced *before* spend).
- **Ledger logs hashes + metrics by default**, not raw text. `--log-text` is an
  explicit opt-in. The privacy boundary is this default, not `.gitignore`.
- **Short text (<~60 words)** scores noisily and as a single coarse window, rely
  on candidate comparison + the `noise_band`, not on small score deltas.

---

## Codex notes (cross-host)

Commands are identical, but the Codex sandbox differs:

- **Run `envcheck` first**, it reports PATH/key/network/log status so failures are
  explicit, not silent.
- **Key default is smart now:** `PANGRAM_API_KEY` wins when set; otherwise the CLI
  can read macOS Keychain service `pangram-fit`. If Codex cannot access Keychain
  or the network from the sandbox, rerun the paid command with appropriate local
  approval rather than embedding the key in the prompt or shell history.
- **For subagents:** free gates are acceptable fallback work, but paid scoring is
  not "unavailable" until an approved/local `envcheck` also shows
  `paid_ready:false`. If escalation is unavailable, hand the gated candidate back
  to the parent for scoring.
- **Restart Codex after the skill symlink is created**, skills are pre-enumerated
  into session context and new symlinks are not hot-loaded.
- If `pangram-fit` is not on PATH, use `uv run --project ~/AI/pangram-fit pangram-fit …`.

---

## The one rule

A low Pangram score buys nothing if you lied to get it. The detector measures
*style*; `claims-diff` protects *truth*; only you can supply genuine specificity.
When the honest options are exhausted, stop and say so, never fabricate to win.
