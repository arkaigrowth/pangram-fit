# Pangram `/v3`, VERIFIED schema + empirical findings (2026-06-25)

Source of truth for the parser. Captured live (HTTP 200) with real API calls.
Real responses saved as fixtures in `tests/fixtures/probe_*.json`.

## Request (empirically confirmed)
- `POST https://text.api.pangram.com/v3`
- Header: `x-api-key: <KEY>`  (NOT `Authorization: Bearer`)
- Body: `{"text": "<string>"}`
- Cost: 1 credit per call.

## Response (HTTP 200), top-level keys
| field | type | notes |
|---|---|---|
| `text` | string | echo of input |
| `version` | string | model version, e.g. `"3.3.2"` |
| `headline` | string | e.g. `"AI Generated"` |
| `prediction` | string | sentence, e.g. `"We believe that this document is fully AI-generated"` |
| `prediction_short` | string | **`"AI"` or `"Human"`**, cleanest scalar verdict |
| `fraction_ai` | float 0-1 | fraction of segments AI |
| `fraction_ai_assisted` | float 0-1 | fraction AI-assisted |
| `fraction_human` | float 0-1 | fraction human |
| `num_ai_segments` | int | |
| `num_ai_assisted_segments` | int | |
| `num_human_segments` | int | |
| `windows` | array | segment windows (see below) |

### `windows[]` element
| field | type | notes |
|---|---|---|
| `text` | string | window text |
| `label` | string | `"AI-Generated"` / `"Human"` / (assisted?) |
| `ai_assistance_score` | float 0-1 | per-window AI score (higher = more AI) |
| `confidence` | string | `"High"` / ... |
| `start_index` / `end_index` | int | char offsets into `text` |
| `word_count` | int | |
| `token_length` | int | |

### Parser notes / gotchas
- **Windowing is COARSE.** A 160-word sample returned a SINGLE window. So text under ~160 words gets ONE global score, no per-region localization. The optimizer cannot rely on segment-level gradients for short/medium copy.
- Cleanest acceptance scalar = `prediction_short` ("AI"/"Human") + `fraction_ai`. Per plan: expose RAW fields first; any composite (`fraction_ai + 0.5·fraction_ai_assisted`) only under `experimental_score`.
- Tolerant parser: require minimal fields (`prediction_short`, `fraction_ai`, `windows`); tolerate added/missing optional fields and version drift (currently `3.3.2`).

## Empirical behavior (5 calls, 2026-06-25)
| sample | words | fraction_ai | prediction_short | window score |
|---|---|---|---|---|
| ai_slop (LinkedIn voice) | 45 | 1.0 | AI | 0.994 |
| short_ai | 14 | 1.0 | AI | 0.991 |
| egg story ("quirky human") | 49 | 1.0 | AI | 0.992 |
| bike story (160w narrative) | 160 | 1.0 | AI | 0.993 |
| casual_text (terse texting) | 29 | **0.0** | **Human** | 0.020 |

### What this means (do NOT lose)
1. **Detector discriminates**, returns the full 0.0-1.0 range. The project is viable; a real gradient exists.
2. **Performed authenticity is caught.** Constructed "casual/quirky" narrative (even with literary texture) scored 1.0 AI. This is Pangram's anti-humanizer training in action, validates the honest framing that only GENUINE texture lowers the score.
3. **CRITICAL for eval harness:** all 5 samples were AI-authored (by Claude). The only one that passed was too terse to carry an AI register. ⇒ **The eval/calibration set MUST use REAL human-written text from external sources, an AI cannot self-generate a trustworthy human baseline.** This is the #1 dependency for the eval harness (PLAN §6.5).
