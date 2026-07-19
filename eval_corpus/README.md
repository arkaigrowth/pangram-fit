# eval_corpus, drop human/AI samples here to validate linter rules

This is the input for `pangram-fit eval` (PLAN §6.5). The harness scores each
sample with Pangram, measures whether each linter rule's hit-density correlates
with the AI-score across the corpus, and writes `rules_validated.json` deciding
which rules have **earned** `gradient_trusted=True`. Until that file exists and
a rule is validated, every linter hint stays advisory hygiene, by design.

## Layout

Put one sample per `.txt` file. The immediate parent directory name is recorded
as the sample's **label** (used for sanity counts, e.g. "do human samples
actually score lower?"):

```
eval_corpus/
  human/    # genuine, human-written text (NOT AI-assisted), the baseline
    sample-01.txt
    sample-02.txt
    ...
  ai/       # AI-generated text, the high-score anchor
    sample-01.txt
    ...
  rewrite/  # optional: agent rewrites, to see where they land
    ...
```

You can also point `--corpus-dir` at any directory anywhere; this folder is just
the convenient default (`pangram-fit eval --corpus-dir eval_corpus`).

## The one thing only you can provide

The single empirical finding from the probe phase (see `SCHEMA.md`): performed /
quirky **AI** text still scores 1.0 AI, an AI cannot self-generate a credible
human baseline. So the `human/` samples must be **genuinely human and external**
(old emails, forum posts, messages, pre-2023 writing you didn't AI-assist). A
few dozen short samples on each side is enough to start; more is better.

## Privacy

`*.txt` files under `eval_corpus/` are **git-ignored**, your real writing is
never committed. Same boundary philosophy as the ledger: the default is "don't
persist your text," and `.gitignore` enforces it here. Only this README and any
generated `rules_validated.json` (which holds correlation stats, not your text)
are tracked.

## Cost

`eval` spends **one Pangram credit per `.txt` sample** (the lint pass is free;
the score is not). A 40-sample corpus = 40 credits. Run `pangram-fit envcheck`
first.
