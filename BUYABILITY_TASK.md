# Task: Buyability Layer — "Can I get this?"

## Context

Repo: `SmileBERTa-portal`. Flask + Python 3.11 API, RDKit server-side, Neon Postgres,
dedicated docking host (2 cores, more disk and RAM than the API tier). Molecules move
between tools through the workspace; the API tier runs close to its memory ceiling with
the two transformer models resident, so **nothing in this task may load a large index into
the API process.**

## What we are building

Right now every tool ends at a hypothesis. A user predicts a fragment, links it, docks it,
profiles it — and is left holding a molecule that may not exist anywhere on Earth.

This adds one answer, everywhere a molecule appears: **can I actually get this?**

Three states, as a badge:

| State | Meaning | Shown |
| --- | --- | --- |
| **Purchasable** | Exact structure is in a vendor catalogue | Supplier count, catalogue ID, link |
| **Close analog available** | Not in stock, but a near neighbour is | Neighbour structure, Tanimoto, **Dock this instead** |
| **Synthesis required** | No commercial source found | SA score, link to retrosynthesis notebook |

The third state is the one no other platform surfaces, and it is often the most useful
thing a designer can learn.

---

## Build it in two stages

Ship stage 1 first and release it. Stage 2 is a separate PR.

### Stage 1 — exact match (cheap, fast, most of the value)

**Canonical SMILES hashing.** For any query, compute the RDKit canonical SMILES, then its
SHA-256. Look that hash up in an indexed Postgres column. Constant time, no fingerprints,
no similarity maths.

**Catalogue source:** download the ZINC **in-stock** subset. Do not take the whole thing —
start with the drug-like and fragment-like in-stock tranches, which is the slice relevant
to this platform and keeps the table in the low millions rather than tens of millions.

```sql
catalog_compounds(
  id, smiles_canonical, smiles_hash, inchikey,
  zinc_id, mw, heavy_atoms, logp,
  fp_bits bytea,          -- 1024-bit folded Morgan r=2, for stage 2
  source, source_version, loaded_at
)
-- unique index on smiles_hash; index on inchikey
```

**Also do an InChIKey match** as a second pass. It catches tautomer and charge-state
differences that canonical SMILES misses, which is a real fraction of near-misses.

**Vendor detail via PubChem.** On an exact hit, call PubChem PUG REST to get supplier count
and a link. Cache the response for 30 days. This is free, it needs no API key, and it is
what turns "in a database somewhere" into "three suppliers have this."

Rate-limit PubChem calls to 5/second per their usage policy, and degrade gracefully: if
PubChem is unreachable, still show the ZINC hit, just without supplier names.

### Stage 2 — similarity search for the close-analog state

**This runs on the docking host, not the API tier.** Expose it as an internal endpoint the
API calls, the same way docking already works.

1024-bit folded Morgan fingerprints, r=2, stored as `bytea`. For a few million compounds
that is a few hundred MB, which fits in RAM on the docking host.

Two-stage search for speed:
- **Prefilter** on popcount bounds. For a Tanimoto threshold T, only compounds whose bit
  count falls within `[popcount(query) × T, popcount(query) / T]` can possibly qualify.
  This eliminates most of the library before any comparison.
- **Then** compute Tanimoto on the survivors with numpy bitwise ops over a packed array.

Return the top 5 neighbours above 0.70. Below 0.70, report nothing rather than offering a
molecule that is not meaningfully related — a bad analog suggestion is worse than none.

Target: under 2 seconds for a few million compounds. If it is slower than that, reduce the
library before reaching for a vector database.

---

## API

```
POST /sourcing/check
  { "smiles": "..." }
  -> {
       "state": "purchasable" | "analog" | "synthesis_required",
       "exact": { "zinc_id": "...", "suppliers": 7, "pubchem_cid": 2244, "url": "..." },
       "analogs": [ { "smiles": "...", "zinc_id": "...", "tanimoto": 0.84, "suppliers": 3 } ],
       "sa_score": 2.8,
       "catalog_version": "zinc-in-stock-2026-11"
     }

POST /sourcing/batch        # up to 200, matches the ADMET batch limit
```

Cache results by `smiles_hash + catalog_version` in Postgres. Sourcing answers change only
when the catalogue is refreshed, so cache aggressively.

---

## Frontend

**The badge goes everywhere a molecule is displayed**: fragment prediction results,
fragment linking candidates, the builder, docking ligand input, ADMET results, workspace
items. One shared component, in the existing design system.

**Compact by default** — a small coloured pill with the state. Click to expand into
suppliers, analogs, and SA score.

**The "Dock this instead" button is the important interaction.** When a designed molecule
is unbuyable but a close analog is purchasable, one click should load the analog into the
current tool and re-run. That is the moment the platform stops being theoretical, so make
it prominent rather than buried in an expanded panel.

**Batch column** in the fragment-linking results table and in batch classification output,
so a user ranking 50 candidates can sort by obtainability.

---

## Honesty requirements

These match how the rest of the platform already behaves.

- `catalog_version` and its load date are shown wherever results appear. A six-month-old
  catalogue is a different answer from a current one.
- "No commercial source found" never renders as "cannot be synthesised" or "does not
  exist." The catalogue is a subset of what is purchasable, and absence is weak evidence.
- Supplier counts come from PubChem and are labelled as such, with a link so the user can
  check.
- The `/credits` page gains entries for ZINC and PubChem with their citations and licence
  terms. Check ZINC's terms before redistributing any of it, and note in the credits what
  the licence permits.

---

## Tests

- Aspirin, caffeine, ibuprofen → purchasable, with suppliers.
- A molecule from fragment linking that is almost certainly novel → synthesis required.
- A known compound written as a non-canonical SMILES → still matches, proving
  canonicalisation works.
- A charged versus neutral form of the same compound → InChIKey pass catches it.
- Benzene against the library → similarity search returns in under 2 s.
- PubChem unreachable → exact match still renders, no error state, no crash.

## Do not

- Do not load the fingerprint index into the API process.
- Do not contact eMolecules, Enamine or any commercial vendor for an API yet. Build on free
  sources, accumulate usage, and approach them later with numbers.
- Do not show analogs below 0.70 Tanimoto.
- Do not add retrosynthesis in this task. Link to the Model Hub notebook; a real route
  predictor is its own project.
