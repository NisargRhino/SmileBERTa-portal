# Site audit

Phase 1.1 and 1.2 of `TEFC_LAUNCH_TASK.md`. Every status below was checked
against the live deployment on 2026-12-21, not inferred from the code.

How to reproduce:

```bash
python3 scripts/audit_site.py          # dead controls, bad links, voice rules
python3 scripts/audit_api.py           # frontend calls vs. backend routes
python3 scripts/audit_site.py --strict # exit 1 if anything is outstanding
```

Both scripts use the Python standard library alone, so they run when the
repo's virtualenv is unavailable. Console errors are the one thing they cannot
see; those were read from a real browser against the live site.

---

## Method

| Check | How | Result |
| --- | --- | --- |
| Page loads | 20 public pages loaded in Chrome against `smileberta-web.onrender.com` | all 200 |
| Console errors | read per page from the browser, after verifying the capture works with a deliberate canary error | **0 across all 20** |
| Internal links | all 25 distinct internal hrefs, including the ones `core.js` injects into nav and footer, fetched from the live host | all 200 |
| External links | 30 citation and reference URLs fetched with curl | all 200 |
| Dead controls | static scan of all 24 templates for anchors, buttons, images and forms with nothing behind them | **0** |
| API routes | 50 Flask routes; the 18 reachable without auth probed live | all as expected |
| Frontend/backend contract | every `SB.api` call site cross-checked against the fields its handler reads | **0 mismatches** |

The dead-control and console numbers are real zeros, not unrun checks. The
first pass of `audit_site.py` reported 5 dead controls and 46 banned words;
all 51 were faults in the scanner, which is why the checker was corrected
before this table was written. See "Scanner corrections" at the end.

---

## Frontend pages

Served as a static site. Render and `serve_frontend.py` both serve `/builder`
from `builder.html`, so routes are extensionless.

| Route | Title | What it does | Status |
| --- | --- | --- | --- |
| `/` | SmileBERTa | Hero, Bert promo, tool grid, pipeline diagram, stats, learn grid, about, CTA | works, copy stale |
| `/pharmacophore` | Pharmacophore Predictor | Per-atom interaction prediction, accuracy panel, reverse pocket→fragment direction, 3D viewer | works |
| `/drug_class` | Drug Classification | Therapeutic class from SMILES, single and batch | works |
| `/combine` | Fragment Linking | Amide and ester bridge linking with Lipinski and QED filters | works |
| `/builder` | Molecule Builder | Atom-by-atom 3D building, MMFF94/UFF optimisation, conformer search | works |
| `/docking` | Docking | AutoDock Vina docking and redocking validation against the docking VPS | works |
| `/studio` | Structure Studio | Chains, backbones, surfaces, ligand inspection | works |
| `/admet` | ADMET Profiler | Absorption, solubility, BOILED-Egg, seven filters, structural alerts | works |
| `/models` | Model Hub | Hugging Face model browser and Colab notebook generator | works |
| `/fragmentation` | Fragment Prediction | Binding-fragment prediction with the RoBERTa model | works, model known weak |
| `/bert` | Bert | Full-page agent conversation | works |
| `/workspace` | Workspace | Saved molecules, docking runs, structures, fragment library | works |
| `/learn` | Learn | Index of the six guides | works |
| `/learn-pharmacophore` | Pharmacophores from crystal contacts | 11-minute guide | works |
| `/learn-fragmentation` | How fragment prediction works | Tokenizers, transformers, decoding | works |
| `/learn-classification` | How drug classification works | SMILES to therapeutic class | works |
| `/learn-docking` | How docking works | Boxes, Vina scoring, poses, redocking | works |
| `/learn-forcefields` | Force fields | MMFF94, UFF, energy minimisation | works |
| `/benchmark` | Benchmark | Scaffold-split numbers for both RoBERTa models | works |
| `/pricing` | Pricing | Tiers | **stub: says free during beta, no real plans** |
| `/credits` | Credits & Citations | Every tool, model and method cited | works |
| `/terms` | Terms & Privacy | Research-only terms, privacy policy | works |
| `/login` | Sign in | Register and sign in | works |
| `/admin` | Admin | Overview and feedback, gated on an admin account | works, not verified signed in |

`/admin` was not exercised while signed in, because doing so needs
credentials. Its two routes answer correctly when unauthenticated.

---

## API routes

`app.py` defines 50 routes. Probed live on 2026-12-21:

| Route | Method | Result |
| --- | --- | --- |
| `/health` | GET | 200, `rss_mb` 172 at idle, Postgres connected, docking reachable |
| `/` | GET | 200 |
| `/drug_classes` | GET | 200 |
| `/admet/references` | GET | 200 |
| `/hf/categories` | GET | 200 |
| `/bert/status` | GET | 200, model `claude-opus-5-5`, free limit 5 |
| `/pharmacophore/status` | GET | 200, macro AUC 0.9912, ablation `uses_the_pocket` |
| `/pharmacophore/accuracy` | GET | 200 |
| `/analyze` | POST | 200 |
| `/depict` | POST | 200, SVG |
| `/classify_smiles` | POST | 200 |
| `/admet` | POST | 200 |
| `/predict_fragment` | POST | 200 |
| `/pharmacophore` | POST | 200 |
| `/pharmacophore/fragments` | POST | 200 for `3PTB` |
| `/builder/from_smiles` | POST | 200 |
| `/combine` | POST | 200 for a valid pair |
| docking service `/health` | GET | 200 |

Auth, workspace, item and admin routes were not probed live because that needs
an account; they are covered by the contract check instead.

### Routes no page calls

Reachable, but nothing in the frontend requests them:

| Route | Handler | Note |
| --- | --- | --- |
| `/batch_fragment` | `batch_fragment` (app.py:634) | batch UI exists for classification, not for fragments |
| `/builder/export` | `builder_export_route` (app.py:594) | builder exports client-side |
| `/download_pdb` | `download_pdb` (app.py:538) | studio downloads from RCSB directly |
| `/get_2d_structure` | `get_2d_structure_route` (app.py:525) | superseded by `/depict` |

None is broken. Each is either dead code to remove or a feature with no entry
point. Decide per route in Phase 7, when the registry lands.

---

## Findings

Ordered by what a visiting mentor would notice first.

### 1. The tool count on the homepage is wrong, today

`frontend/index.html:219` reads "Eight tools. One discovery pipeline." The
registry in `core.js` holds **nine**. The site undersells itself and the
number is about to change again. Phase 1.3 replaces it with a derived value.

Other hardcoded counts: `core.js:97` has a stale comment about Bert driving
"the other eight". `README.md:101` says Bert has eight tools, which is correct
and is a different count. `learn-classification.html:73` says QED combines
eight properties, which is chemistry and stays.

### 2. A link to this site previews as nothing

No page has Open Graph or Twitter card tags, and there is no social image
asset. Pasted into Slack or LinkedIn, the site shows a bare URL. The brief
calls this out explicitly and it is the cheapest fix with the widest reach
during an accelerator.

Also missing: `rel="canonical"` on every page, `sitemap.xml`, `robots.txt`.
Phase 10.3 depends on all three.

### 3. Seven pages have no meta description

`admet`, `admin`, `combine`, `login`, `models`, `pharmacophore`, `workspace`.
Search engines and link previews fall back to whatever text they scrape first.

### 4. Voice rules: 127 violations in reader-facing copy

Counted only in text a visitor reads. CSS, SVG attributes and DOM identifiers
are excluded.

| Kind | Count |
| --- | --- |
| em dash | 108 |
| contrast phrasing | 18 |
| "navigate", to review | 1 |
| banned marketing words | 0 |

Worst files: `learn-pharmacophore.html` (10), `terms.html` (9),
`pharmacophore.js` (9), `learn-docking.html` (8), `index.html` (7),
`pharmacophore.html` (7).

Every page title uses an em dash as its separator, which is 20 of the 108 on
its own. The single "navigate" is in `builder.js:18`, naming the tool that
rotates the 3D view. That use is literal, which the brief permits, so it
stays.

No banned marketing word appears in any user-facing string. The first scan
claimed 46; all 46 were the CSS property `transform`.

### 5. Fragment Linking returns a chemistry error for a missing field

`POST /combine` with no body answers:

> No suitable carbon atoms found in one or both fragments for bond formation.

The guard above it is meant to catch this, but `Chem.MolFromSmiles('')`
returns an empty molecule rather than `None`, so an absent field passes
validation and fails later inside the chemistry. The user-facing message
names the wrong cause. Low severity, and exactly the sort of error state
Phase 1.4 is about.

### 6. Bert runs the largest model by default

`/bert/status` reports `claude-opus-5-5` with a 5-turn free limit. This is
the whole subject of Phase 3 and the reason the cost number is unknown.

### 7. Pricing is a stub

`/pricing` says free during beta. Phase 5.4 replaces it. Nothing on it is
wrong, but nothing on it is real either.

---

## What is not broken

Worth recording, so later work does not go looking:

- No dead controls. Every button, anchor, image and form on all 24 templates
  is wired to something.
- No console errors on any page.
- No broken links, internal or external.
- No frontend/backend contract mismatch. The one flagged field,
  `probe: true` sent to `/pharmacophore/fragments` by `pharmacophore.js:123`,
  is deliberate: the handler ignores it, and the page distinguishes a 503 from
  a 400 to learn whether the reverse checkpoint is loaded. Leave it.
- Memory is healthier than `CLAUDE.md` records. `/health` reports 172 MB at
  idle against the documented ~404 MB, because models now load lazily. The
  512 MB ceiling still applies once Bert's first request imports the SDK.

---

## Scanner corrections

The checkers are part of the deliverable, so their own fixes are recorded.

| Symptom | Cause | Fix |
| --- | --- | --- |
| 5 dead controls in `admet.html` and `builder.html` | handlers read `b.dataset.mode` and `b.dataset.o`; the scan looked for the literal `data-mode` | `hook_referenced()` also checks the camelCase `dataset.*` form |
| 46 banned words | the CSS property `transform` is also a banned marketing word | voice checks run on prose only: text nodes, human-facing attributes and JS string literals, never CSS or SVG |
| "landscape" flagged as marketing copy | it is a DOM element id passed to `getElementById` | strings handed to a DOM lookup are excluded |
| 9 method mismatches | the same path is registered once per method; a dict keyed by path kept only the last | methods and body keys merged per path |
| `/dock/validate` called with GET | the call is `api('/dock/validate/' + jobId)`; a literal ending in a slash is a parameter prefix | `normalise()` appends `<var>` to a trailing slash |
| `/dock` and `/items` called with GET | `{ body, timeout }` is ES6 shorthand for `body: body` | a bare `body` property counts as a POST, and the keys are treated as unreadable from the call site |
