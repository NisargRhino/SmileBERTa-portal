# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running locally

```bash
# Backend (port 5001)
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-render.txt
python app.py                      # docking needs a `vina` binary on PATH (or VINA_BIN)

# Frontend (no build step)
python3 serve_frontend.py            # http://localhost:8080 (serves /builder as builder.html, like Render)
```

```bash
# Tests (redocking validation)
python3 tests/test_redock.py                      # unit tests, no network, no Vina
REDOCK_INTEGRATION=1 python3 tests/test_redock.py # + real PDB fetches and real docking runs
```

`frontend/assets/js/core.js` points at `http://localhost:5001` automatically when served from localhost, otherwise at `https://api.smileberta.com`. Override with `localStorage.sb_api`.

## Architecture

**Two Render services** (`render.yaml`): `smileberta-api` (Docker, Flask + PyTorch models, accounts) and `smileberta-web` (static site from `frontend/`). **Docking is a third service that does not run on Render** — `Dockerfile.dock` → `dock_service.py` (Vina only, no PyTorch) is deployed to a dedicated VPS; see `deploy/README.md` for how to ship to it, since pushing to GitHub does not. It is separate for two reasons: Vina pushed the ML API past the 512 MB free-tier limit (OOM restarts), and Vina is CPU-bound, where Render charges roughly ten times as much per core. The frontend calls `SB.DOCK_API` for `/dock` and `/dock/validate`.

**Backend modules:**
- `app.py` — all routes: auth (`/register`, `/login`, `/me`, `/account/password`), workspace items (`/items` CRUD, kinds: molecule, fragment, classification, combination, docking, structure), fragment library, `/analyze`, `/depict`, builder (`/builder/*`), ML (`/predict_fragment`, `/classify_smiles`, batch variants, `/combine`), docking (`/dock`, `/dock/<job_id>`, `/dock/validate`, `/dock/validate/<job_id>`), ADMET (`/admet`, `/admet/batch`, `/admet/references`), Hugging Face browser and notebook generator (`/hf/categories`, `/hf/models`, `/notebook`), and Bert (`/bert/status`, `/bert/chat`).
- `bert.py` — the agent. See the Bert section below.
- `admet.py` — RDKit-derived ADMET: absorption, ESOL solubility, BOILED-Egg, seven drug-likeness filters, PAINS/Brenk alerts. **Every number cites a published basis; endpoints that would need a trained model (CYP, hERG, Ames, LD50) are deliberately reported as unavailable rather than estimated.** Do not add invented predictions here.
- `tools_extra.py` — the Phase 7 tools, all CPU-only or a free public API: AlphaFold
  structure fetch (UniProt lookup plus per-residue pLDDT), standardisation and format
  conversion, liability filters, and fingerprint/SMARTS search. **PAINS, Brenk and NIH are
  not equivalent and must not be summed**: PAINS means assay interference and is a red
  flag, Brenk and NIH are advisory and marketed drugs match them routinely. Aspirin is
  amber, not red. Atom indices for highlighting come from `FilterMatch.atomPairs`, not
  `atomPairsMatched`, which does not exist in RDKit 2023.9.6.
- `tools_chem.py` — Phase 7 part two, all native RDKit, no new dependency. Matched
  molecular pairs (`rdMMPA`, the same Hussain-Rea fragmentation mmpdb is built on),
  Bemis-Murcko scaffolds and R-group tables, and interaction fingerprints derived from
  the docking service's own contacts. **A single cut reports an empty core with both
  halves in `chains`**; reading only non-empty cores returns no pairs at all, which is how
  this first shipped. Candidates are prefiltered by fingerprint similarity: a full
  fragment index over the library measured 206 MB and would OOM the API. **`find_pockets`
  is deliberately not registered as a tool** — validated at 6.5 to 11.2 Å from the true
  site on 3PTB and 1M17, which is too far to place a docking box. Its numbers are in the
  module docstring; a real pocket finder needs fpocket on the image.
- `tools_bio.py` — Phase 7, free public APIs only. ChEMBL target search, measured
  potencies with their assays, annotated drugs; UniProt entries, sequence properties and
  Needleman-Wunsch pairwise alignment. **ChEMBL's own relevance order does not put the
  obvious answer first** (searching EGFR returned a complex and the mouse entry above
  human CHEMBL203), so results are re-ranked. Potencies are rendered with a unit that
  preserves magnitude, because fixed decimals turned 0.0005 nM into "0.000 nM", and
  records below a femtomolar are flagged as transcription errors rather than deleted.
  **NCBI BLAST is deliberately absent**: a minutes-long submit-and-poll job against one
  gunicorn worker would stall the service.
- `library.py` — Phase 8. Conversations and their messages, saved prompts with {named}
  variables, projects, and storage accounting on `items.bytes`. **Deleting a project
  unlinks its contents and never deletes them.** Over the storage cap a new save is
  refused with the reason; nothing existing is touched. `collect_sse` and `title_from`
  live here rather than in `app.py` so Bert's persistence is testable without importing
  Flask or PyTorch.
- `academy.py` — Phase 9. Course content is parsed from `content/academy/`, never stored
  in the database, so a lesson is reviewable in a pull request. Front matter is simple
  key/value and questions are a fenced JSON block (not YAML: PyYAML is not a declared
  dependency and the API is near its memory ceiling). **Question answers never reach the
  client**; grading happens server-side and a test asserts no `answer` key appears in any
  public payload. Certificate codes are `secrets.token_hex(9)` and reissuing returns the
  existing code so a shared verification URL keeps working.
- `metrics.py` — Phase 10. Signups, activation within 24 hours, weekly active, conversion,
  MRR, churn, measured Bert spend, cost per active user, gross margin and the funnel.
  **A metric that cannot be computed returns `None`, never 0** — a product with no
  subscriptions must not report 0% churn. Yearly subscriptions count at their monthly
  equivalent. Definitions ship in the payload beside the values.
- `notebooks.py` — generates Colab-ready notebooks wired to a user's CSV.
- `combine_frag.py` — amine/ester bridge linking with Lipinski and QED filters.
- `dock_service.py` — the standalone docking service deployed to the VPS (not imported by `app.py`). It owns `/dock`, `/dock/<job_id>` and the redocking-validation routes (`/dock/validate`, `/dock/validate/<job_id>`), which `app.py` mirrors so local development (where `SB.DOCK_API` is the local API) keeps working.
- `redock.py` — redocking validation ("Validate this setup" on `/docking`): pick the co-crystallised ligand, rebuild it from its chemical-component definition, dock it back into a box derived from the crystal ligand and measure symmetry-corrected heavy-atom RMSD against the crystal pose with `rdMolAlign.CalcRMS` (**never** `GetBestRMS` — superposing before measuring would answer the wrong question). Verdict bands are ≤2 Å reliable, ≤3 Å marginal, above that unreliable; **do not soften them, and do not add retry-until-it-passes logic** — an "unreliable" verdict is a successful run. The crystal coordinates are never used as the docking starting point: an independently embedded conformer is what makes the test real, and `start_rmsd` in the result records that it differed.
- `db.py` — Postgres when `DATABASE_URL` is set (production: Neon, set on `smileberta-api` in Render), SQLite otherwise (local dev only — Render's free disk is wiped on every sleep/redeploy). One fresh Postgres connection per request; never falls back to SQLite when `DATABASE_URL` is set (returns 503 until the DB is reachable). Usernames are stored lowercase.
- `models.py` — LRU cache for the two RoBERTa models. `MODEL_CACHE_SIZE=1` on the free tier (512 MB RAM) keeps one model resident. Do not int8-quantize: it changes ~15% of fragment outputs.
- `fragpred.py` / `predict_drug_classification.py` — inference. Invalid fragment SMILES → external corrector → nearest of `unique_smile5.csv`. Class text → nearest label in `drugclassoptions_final1.csv` by Levenshtein.
- `chem_tools.py` — RDKit analysis, depiction, MMFF94/UFF optimisation with animation frames, ETKDG conformer search.
- `docking.py` — Open Babel receptor/ligand PDBQT prep, AutoDock Vina subprocess in a background thread (single gunicorn worker; jobs are in memory), contact/H-bond analysis. The job queue is a priority queue: validation runs are submitted at priority 1 so they never delay someone's real docking, and cost half a slot against the hourly rate limit.

**Content:** `content/academy/<course>/` holds one Markdown file per unit plus a
`course.md`. Unit order comes from the filename prefix (`03-smiles.md`). A malformed
question file raises at load rather than being skipped, because a course that silently
loses its last unit is worse than one that fails loudly.

**Pricing honesty:** `config/pricing.py` carries an `UNBUILT` set naming the tier keys
that are planned but do not exist — currently `seats` (no organisation or invite flow),
`api_calls_per_month` (no route accepts a key) and `docking_queue` (the queue is real but
nothing reads a subscriber's plan to set priority). The pricing page renders these apart
from the table, struck through, under "Planned, not included in this price", and
`tests/test_pricing.py` fails if one is ever presented as an included feature. **Remove a
key from `UNBUILT` on the day the feature is built, not before.**

**Generators (single source of truth):** `scripts/sync_registry.py` writes the
`TOOLS`/`LEARN`/`TIERS` block in `core.js` from `config/`; `scripts/sync_meta.py` writes
every page's title, description, canonical, OG, Twitter and JSON-LD plus `sitemap.xml`.
Both are idempotent and `--check` fails if stale, which `tests/test_registry.py` enforces.
`scripts/audit_site.py` finds dead controls and voice violations; `scripts/audit_api.py`
cross-checks every `SB.api` call against the fields each handler reads. Run all four
before a deploy.

**Frontend:** vanilla HTML/JS, no build step. Shared design system `assets/css/styles.css`; shared runtime `assets/js/core.js` (window.SB: API client, auth, nav/footer injection, toasts/modals, saveItem, RDKit.js depiction, 3Dmol helpers). One script per page in `assets/js/`. Tools: fragmentation, drug_class, combine, builder, docking, studio, admet, models; plus workspace, login, pricing, credits, admin, terms and the learn pages.

## Bert (the agent)

`bert.py` is a Claude model wired to the platform's own Python functions — eight tools:
`analyze_molecule`, `predict_fragment`, `classify_drug`, `link_fragments`, `admet_profile`,
`dock`, `inspect_structure`, `search_papers` (Europe PMC). It plans multi-step work from one
plain-language request, runs the tools in order and reports back.

- **Tools call Python directly, never the platform's own HTTP API** — one process, no round
  trip, and no chance of the agent authenticating as another user.
- **Tool results are deliberately small.** The real endpoints return SVGs, conformers and full
  pose geometry; none of that helps a language model and all of it costs tokens. Keep new tools
  to numbers and identifiers, and let the UI link out for pictures.
- Every tool call is streamed to the browser as it happens, with arguments and result. `/bert/chat`
  is SSE; the browser parses it in `bert-chat.js`.
- **Only turns that reached the model are billed against the quota.** A rejected key or an
  unreachable API burns no tokens and must not consume somebody's daily allowance.

**Frontend:** `bert-chat.js` owns the conversation (sessionStorage-backed, shared between
surfaces, so the corner panel and the full page are one thread); `bert-launcher.js` is the
docked FAB injected on every page by `core.js`; `bert.js` + `bert.html` are the full page.
Bert is deliberately **not** in `SB.TOOLS` — he is the way to drive the other eight, not a ninth.

**Config** (environment, on `smileberta-api`): `ANTHROPIC_API_KEY` (required; users may also
supply their own via the `X-Anthropic-Key` header), `BERT_MODEL`, `BERT_EFFORT`,
`BERT_FREE_TURNS`, `BERT_MAX_TOOL_CALLS`, `BERT_MAX_DOCKS`, `DOCK_API`, `BERT_DOCK_TIMEOUT`.

**Cost:** the fixed prefix is ~2,100 tokens resent on every call in the loop and there is no
prompt caching yet, so a two-tool turn costs roughly 6¢ on `claude-opus-5-5`. Model and free-turn
cap are env vars for exactly this reason — changing them needs no deploy.

## Deployment notes

- **Do not rename `requirements-local.txt` back to `requirements.txt`** — Render auto-detects Python from it and breaks the static site.
- The Dockerfile installs `requirements-render.txt`, downloads the Vina 1.2.7 binary and bakes both Hugging Face models into the image.
- Static site sends `Cache-Control: no-cache`; when testing locally, hard-reload after JS edits.
- **The docking host does not auto-deploy.** Pushing to GitHub ships the API and the web site only; the VPS needs an explicit redeploy, and the script can silently do nothing. See `deploy/README.md`.
- **`smileberta-api` is near its memory ceiling.** It idles at ~404 MB and reaches ~565 MB once Bert's first request lazily imports the Anthropic SDK, against a 512 MB tier. It has been stable there, but assume no headroom: do not add a resident model or another heavyweight import without measuring `/health`'s `rss_mb` afterwards.
- `BERT_FREE_TURNS` was declared in `render.yaml` but never reached the service, so `smileberta-api` may not be blueprint-managed. Set Bert's environment variables in the Render dashboard and verify with `/bert/status`, rather than assuming a `render.yaml` edit will apply.
