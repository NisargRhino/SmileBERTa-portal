# SmileBERTa: TEFC Launch Build

Single build brief. Work the phases in order. Phases 1 through 5 gate everything else, so do not start Phase 6 until Phase 5 passes its checklist.

This is several weeks of work, not one session. Commit at the end of every phase with the phase name in the message so progress is recoverable.

---

## 0. HUMAN TASKS: Nisarg does these, Claude Code cannot

Do these first. Several phases are blocked without them.

1. **Buy the domain.** Check `smileberta.com` at Cloudflare Registrar (sells at cost, about $10.44/yr, no markup, free WHOIS privacy). If taken, in order of preference: `smileberta.app`, `smileberta.bio`, `usesmileberta.com`. Avoid `.ai` (about $70/yr) and avoid `.xyz` (cheap first year, reads as spam to a lab). Put the registrar login in a password manager.
2. **Create a Stripe account** at stripe.com. Business type: individual/sole proprietor is fine while unincorporated. Get the test-mode publishable key and secret key. Put them in `.env`, never in the repo.
3. **Upgrade the Render web service to Starter ($7/mo).** The free tier sleeps and the first request takes 15 to 50 seconds. Every link you send to a mentor, investor or lab lands on a loading spinner. This is the single highest-value $7 you will spend.
4. **Confirm the Bert cost number.** Pull the last 30 days of API spend and divide by the number of Bert messages served. Write the real number into `config/pricing.py` as `OBSERVED_COST_PER_BERT_MESSAGE`. Every limit in Phase 5 is derived from it.
5. **Headshot** is already in the `smileberta-portal` folder. Leave it where it is; Phase 3 will find and optimize it.

---

## 1. GROUND RULES: apply to every phase

### Writing voice
Every string you write or rewrite in the UI, docs, emails, error messages and course content follows these:

- **No em dashes.** Not one, anywhere. Use a period, a comma, or a colon.
- **No contrast phrasing.** Never "not X, but Y", "isn't X, it's Y", "rather than", "instead of", "more than just". Write the flat declarative instead. Bad: "SmileBERTa isn't just a toolkit, it's a workspace." Good: "SmileBERTa is a workspace."
- **No AI-marketing vocabulary.** Banned: leverage, seamless, unlock, empower, revolutionize, game-changing, cutting-edge, robust, harness, elevate, transform, journey, landscape, delve, realm, testament, tapestry, navigate (unless literal).
- **Short sentences.** Under 25 words. Plain words over technical ones wherever a plain word exists.
- **Second person.** "You give it a molecule" beats "users provide molecules".
- **No exclamation marks** outside of a genuine success toast.
- Run a grep for `-` and for the banned word list across all templates and JS at the end of each phase. Zero hits before you commit.

### Engineering rules
- **Every limit, price and cost is a named constant in one file**, `config/pricing.py`. Nothing hardcoded in a template or a route handler. These numbers will change weekly in the first months.
- **Feature flags** for anything user-visible that is half-built. A dark feature is better than a dead button.
- **No new paid services.** The only costs are Render Starter, the Hetzner box, the domain, Stripe's per-transaction fee, and model API usage. If a tool needs a GPU or a paid API, it does not go in.
- **Migrations, not manual SQL.** Every schema change gets a migration file.
- **Tests on the metering code.** Limits that fail open cost real money.

---

## PHASE 1: Audit and repair

Goal: nothing on the site is broken, stale or lying.

### 1.1 Build an inventory
Crawl every route in the Flask app. Produce `docs/AUDIT.md` with a table: route, page title, what it does, status (works / broken / stub / dead).

### 1.2 Find and fix every dead control
Script a check that loads each page with Playwright and:
- Lists every `<a>` with no `href`, `href="#"`, or an href that 404s.
- Lists every `<button>` with no click handler bound.
- Lists every form with no action or a handler that returns 500.
- Lists every image with a missing src.
- Captures console errors per page.

For each finding: fix it, or hide it behind a feature flag, or remove it. Do not leave a control that does nothing.

### 1.3 Kill every hardcoded count
The homepage says "Eight tools. One discovery pipeline." The tool count is going to change twice in this build. Replace every hardcoded count with a value derived from the tool registry.

- Create `TOOL_REGISTRY` as the single source of truth: id, name, slug, one-line description, category, tags, tier gate, enabled flag.
- Homepage headline, nav dropdown, footer, the toolkit grid, the Bert capability list, and the About page all read from it.
- Grep the whole repo for `eight`, `Eight`, `8 tools`, `nine`, `ten` used as a tool count. Zero hits when done.

### 1.4 Content pass
Rewrite every page's copy under the voice rules above. Pay special attention to:
- Homepage hero and the three value props
- Every tool page intro paragraph
- The Learn pages
- Error and empty states, which are usually the most robotic text on a site
- The Bert welcome message and example prompts

### 1.5 Consistency
- One name: "SmileBERTa", styled the same everywhere.
- One voice for the agent: "Bert".
- Consistent casing in headings. Sentence case throughout, not Title Case in some places.
- Favicon, OG image, meta description and page titles on every route. Check what a link to the site looks like when pasted into Slack and LinkedIn.

### Phase 1 checklist
- [ ] `docs/AUDIT.md` exists and every row is `works`
- [ ] Playwright crawl reports zero dead controls and zero console errors
- [ ] Zero em dashes in the repo's templates and JS
- [ ] Zero banned words
- [ ] Tool count is dynamic everywhere

---

## PHASE 2: About page and Techstars backing

### 2.1 Backers strip
Build a "Backed by" strip matching the reference screenshot: a dark pill reading **Techstars** and a light pill reading **Emory Hatchery Center for Innovation**. Place it on the homepage below the hero, and in the footer on every page.

Exact wording to use, nothing more: "Backed by Techstars Emory Founder Catalyst and the Emory Hatchery Center for Innovation." Do not claim investment, funding, or endorsement. It is an accelerator cohort, and a mentor reading an overclaim will discount everything else on the page.

Do not reproduce the Techstars or Emory logos. Use text pills, as in the screenshot.

### 2.2 About page at `/about`
Sections, in this order:

**Hero.** Headshot on the left (optimize it: WebP, max 800px, lazy loaded, with a JPEG fallback). On the right: name, "Founder, SmileBERTa", and one line on what the company is.

**What SmileBERTa is.** Three short paragraphs. What it does, who it is for, why the price matters. No jargon. Written for someone who has never heard of drug discovery.

**Why I built it.** First person, honest, short. The real story: four years in Dr. Harman Brah's lab starting in high school, working around software the lab could not afford. Do not inflate it.

**Where it stands.** Live numbers pulled from the database, not hardcoded: active users, labs using it, tools available, molecules processed. If a number is not yet worth showing, leave it out rather than showing a zero.

**The science.** One short section linking to the model cards, the benchmark page and the Hugging Face profile. Keep the honest-evaluation framing: every model ships with a page showing where it fails.

**Backed by.** The strip from 2.1, with one sentence on the program and its dates (January through April 2027, Demo Day in late April).

**Contact.** Email, LinkedIn, GitHub, Hugging Face. Add a short "for labs" form that writes to a `lab_inquiries` table and emails you. This is a lead capture and it matters more than it looks.

### 2.3 Press kit at `/about/press`
Low effort, high payoff during an accelerator. A logo SVG, a one-line description, a one-paragraph description, the founder bio in 50 and 150 word versions, and the headshot at full resolution. Mentors and program staff will ask for exactly these.

### Phase 2 checklist
- [ ] Backers strip on homepage and footer, text only, no logos
- [ ] About page renders with the real headshot, optimized
- [ ] Live stats come from the database
- [ ] Lab inquiry form writes to the database and sends an email
- [ ] Press kit page exists

---

## PHASE 3: Cut Bert's cost per message

**Do this before Phase 4. Every price and limit depends on the number this phase produces.**

Today a Bert message costs roughly $0.20, and up to $0.30 on a long one, because it runs a large model with 24 tool calls per turn. At 5 free turns per user per day, 20 users can cost $600 a month against $0 revenue. That ends here.

### 3.1 Model routing
Classify each incoming request before dispatch:

- **Simple** (one tool, no chaining: "classify this molecule", "what's the molecular weight") → smallest model available.
- **Standard** (two to four tools, light reasoning) → mid-tier model.
- **Complex** (five or more steps, comparison, interpretation) → largest model.

Default must be the mid-tier model. The largest model is opt-in per request, shown in the UI as a toggle, and metered at a higher rate.

### 3.2 Prompt caching
The tool definitions and system prompt are large and identical on every call. Enable prompt caching on that prefix. This alone typically cuts input cost 80 to 90 percent on a multi-turn conversation.

### 3.3 Trim the context
- Cap tool-result payloads injected back into the conversation. A docking result is a large JSON blob; summarize it to the fields that matter and keep the full result behind a reference the user can open.
- Truncate conversation history to the last N turns plus a running summary.
- Cap total tokens per turn, not just tool calls.

### 3.4 Instrument it
Log per message: model used, input tokens, cached tokens, output tokens, tool calls, and computed cost. Write to a `bert_usage` table. Build `/admin/costs` showing cost per message over time, cost per user, and the distribution. You cannot price what you cannot see.

### Phase 3 checklist
- [ ] Routing implemented, mid-tier is the default
- [ ] Prompt caching on and verified in the logs
- [ ] `bert_usage` table recording real cost per message
- [ ] `/admin/costs` dashboard live
- [ ] **Measured average cost per message written into `config/pricing.py`**

Target: **$0.05 per message or less.** If you land above $0.08, the caps in Phase 4 must shrink proportionally using the formula there.

---

## PHASE 4: Plans, limits and metering

### 4.1 The cost model

Fixed monthly costs at launch:

| Item | Cost |
| --- | --- |
| Render Starter web service | $7.00 |
| Hetzner docking VPS | ~$6.00 |
| Domain, amortized | ~$1.00 |
| Neon Postgres (free tier) | $0.00 |
| **Fixed total** | **~$14/month** |

Variable costs:
- Bert message: use the measured number from Phase 3. Target $0.05.
- Docking job: marginal cost is effectively zero until the Hetzner box saturates. Treat docking as a **capacity** limit, not a per-unit cost. Measure jobs per hour the box sustains and set queue depth from it.
- Every other tool (RDKit, ADMET, pharmacophore inference, property panels, viewers, literature): effectively zero.
- Stripe: 2.9% + $0.30 per transaction.

**Breakeven: two Researcher subscriptions.**

### 4.2 The tiers

Prices are deliberately low. The goal this year is users and evidence, not margin.

| | **Free** | **Researcher** | **Lab** |
| --- | --- | --- | --- |
| Price | $0 | **$9/mo** or **$90/yr** | **$79/mo** or **$790/yr** |
| Seats | 1 | 1 | 10 |
| Bert messages / month | 10 | 120 | 1,200 pooled |
| Large-model Bert messages | 0 | 15 | 150 pooled |
| Docking jobs / month | 5 | 100 | 1,000 pooled |
| Docking exhaustiveness | 8 | up to 32 | up to 32 |
| Ligands per docking batch | 1 | 10 | 100 |
| Prediction tools / day | 50 | 1,000 | 1,000 per seat |
| Saved sessions | 3 | unlimited | unlimited + shared |
| Storage | 100 MB | 2 GB | 20 GB |
| API calls / month | 0 | 500 | 5,000 |
| Docking queue | standard | priority | priority |
| Academy | first unit of each course | everything + certificates | everything + instructor view |
| Support | community | email | email + onboarding call |

**Overage packs**, so hitting a cap creates revenue instead of a refund request:
- 100 extra Bert messages: $5
- 100 extra docking jobs: $5

**Annual billing is two months free.** Push it hard. It fixes cash flow and cuts churn.

### 4.3 The sizing formula

Write this into `config/pricing.py` as a comment and a test:

```
max_messages_per_month <= (monthly_price * 0.40) / measured_cost_per_message
```

Forty percent of revenue is the ceiling on worst-case variable cost. At $9/mo and $0.05 per message that allows 72, and the table above says 120 because most users will use a fraction of the cap. **If the measured cost comes in at $0.10, cut Researcher to 36 messages or raise the price to $19.** Do not ship a cap the math does not support. Add a unit test that fails the build if any tier violates the formula at the configured cost.

### 4.4 Metering implementation

- `usage_events` table: user_id, org_id, tool, units, cost_estimate, created_at.
- A decorator on every tool route that checks the limit before running and records the event after.
- Fail **closed**. If the meter errors, deny the call and log it. An open meter is an unbounded bill.
- Period resets on the subscription anniversary, not the calendar month.
- Pooled limits for Lab tier roll up to the org, not the user.
- Cache current usage in Redis or an in-process TTL cache so the check is not a database round trip on every call.

### 4.5 Limit UX
- A usage meter in the account menu: used / allowed, per resource, with days until reset.
- Warn at 80 percent inside the Bert chat and on tool pages.
- At the cap, show a clear message naming the limit, when it resets, and two buttons: upgrade, or buy an overage pack. Never a generic error.
- Free users see what the next tier would give them at the exact moment they hit the wall. That is the highest-converting surface on the site.

### Phase 4 checklist
- [ ] `config/pricing.py` holds every price, limit and the measured cost
- [ ] Unit test enforces the sizing formula
- [ ] Metering decorator on every tool route, failing closed
- [ ] Pooled limits work for Lab orgs
- [ ] Usage meter visible to the user
- [ ] Cap screens offer upgrade and overage

---

## PHASE 5: Payments with Stripe

Stripe has no monthly fee. You pay 2.9% + $0.30 per successful charge and nothing else. Link, the one-click checkout, is built into Stripe Checkout at no extra cost.

### 5.1 Setup
- Products and prices in Stripe: Researcher monthly, Researcher annual, Lab monthly, Lab annual, and the two overage packs as one-time prices.
- Build everything in **test mode** first. Use Stripe's test cards. Do not touch live keys until the whole flow passes.
- Keys in environment variables. Never in the repo, never in client-side JS.

### 5.2 Flow
- **Stripe Checkout** for the purchase, hosted by Stripe. Do not build a card form. It handles Link, Apple Pay, Google Pay, SCA and tax collection for free, and it keeps card data entirely off your servers.
- **Stripe Customer Portal** for cancel, upgrade, downgrade, payment method and invoices. This is a configuration page in the Stripe dashboard plus one route in your app. It removes almost all billing support work.
- **Webhooks** are the source of truth, not the redirect back from Checkout. Handle: `checkout.session.completed`, `customer.subscription.created`, `customer.subscription.updated`, `customer.subscription.deleted`, `invoice.paid`, `invoice.payment_failed`.
- Verify the webhook signature. Make handlers idempotent: Stripe retries, and a double-grant of entitlements is a real bug.
- Keep a `subscriptions` table mirroring Stripe state: user_id or org_id, stripe_customer_id, stripe_subscription_id, plan, status, current_period_end.

### 5.3 Entitlements
- One function, `get_entitlements(user)`, returns the tier and all limits. Everything else calls it. Never check `plan == "researcher"` scattered through the code.
- Grace period: on `invoice.payment_failed`, keep access for 7 days and show a banner. Dunning is Stripe's job; let it retry.
- On cancel, access runs to `current_period_end`, then drops to Free. Never delete their data on downgrade. Make it read-only above the Free storage cap instead.

### 5.4 Pricing page
Replace "coming soon" with a real page.
- Three columns, Researcher marked as the common choice.
- Monthly and annual toggle, annual showing "2 months free".
- A short FAQ: what happens at the cap, can I cancel anytime, do you keep my molecules, is there an academic discount.
- Say plainly that data is private to the account and is not used to train models. Academic users will ask and a clear answer removes an objection.

### 5.5 Lab tier mechanics
- An org can invite members by email.
- Admin sees per-seat usage.
- Shared library and shared sessions within the org.
- A "request a quote" path for labs that need an invoice instead of a card. Universities often cannot pay by card. Stripe Invoicing handles this and is free.

### Phase 5 checklist
- [ ] Full purchase, upgrade, downgrade and cancel tested end to end in test mode
- [ ] Webhooks verified, idempotent, and the subscriptions table stays in sync
- [ ] `get_entitlements` is the only path to limits
- [ ] Customer Portal reachable from the account menu
- [ ] Pricing page live with no "coming soon" anywhere
- [ ] Invoice path exists for labs

---

## PHASE 6: Domain

### 6.1 Point it
- Add the custom domain in Render, add the DNS records at the registrar, confirm the certificate issues.
- Serve `www` and apex, redirect one to the other permanently. Pick apex as canonical.
- 301 every `*.onrender.com` URL to the new domain so nothing already shared breaks.
- Update every absolute URL in the codebase, the OG tags, the sitemap, `robots.txt`, the model cards on Hugging Face, the GitHub README, and your LinkedIn.

### 6.2 Email
Set up `nisarg@<domain>` and `hello@<domain>`. Cloudflare Email Routing forwards to your Emory inbox for free. Sending as that address from Gmail is free too. A founder emailing a PI from a real company address converts better than a gmail address.

Add SPF, DKIM and DMARC records. Cold outreach from a domain with no auth records lands in spam.

### Phase 6 checklist
- [ ] Domain live over HTTPS, apex and www both resolve
- [ ] Old Render URLs redirect
- [ ] No hardcoded onrender.com left in the repo
- [ ] Email forwarding works, SPF/DKIM/DMARC set

---

## PHASE 7: New tools

Target: from 8 to 20+ tools, with zero new recurring cost. Everything below is open source, CPU-only, or a free public API.

**Nothing that needs a GPU goes in.** That rules out running AlphaFold3, Boltz, RFdiffusion, DiffDock and OpenFold yourself. Where structure prediction is needed, fetch a precomputed structure instead.

### 7.1 The ten that matter most

1. **AlphaFold Structure Fetch.** Query the AlphaFold Protein Structure Database API by UniProt ID or gene name. Returns the predicted structure with per-residue confidence (pLDDT), colored in the viewer. 200M+ structures, free API, no compute. This gives you an AlphaFold tool for $0.
2. **Pocket Finder (fpocket).** Detects binding pockets on any structure and ranks them. Feeds the docking box automatically, which removes the hardest manual step in the current docking flow. Open source, CPU, fast.
3. **Second docking engine (smina).** A Vina fork with custom scoring functions. CPU-only, drop-in.
4. **Consensus Docking.** Runs Vina and smina on the same input and shows where they agree and disagree, with RMSD between the top poses. **This is the feature you pitch as your differentiator. Build it properly and feature it on the homepage.**
5. **Interaction Fingerprint (ProLIF).** Takes a docked pose or a crystal complex and lists the actual contacts: hydrogen bonds, salt bridges, pi-stacking, hydrophobic. You already use ProLIF to label training data, so the dependency is in the repo. Pairs with the pharmacophore predictor: predicted versus observed, side by side.
6. **Similarity and Substructure Search.** RDKit fingerprints over a local ChEMBL subset. "Find me molecules like this one." Add SMARTS substructure search. Use a prebuilt index so queries are milliseconds.
7. **Matched Molecular Pairs (rdkit mmpdb).** Given a molecule, show single-change analogs and how that change moved measured properties. This is literally how medicinal chemists think, and almost no free tool exposes it.
8. **Conformer Generator.** RDKit ETKDG plus MMFF94 minimization. Generate, minimize, cluster, download as SDF. Feeds docking and the viewer.
9. **Structure Prep and Standardizer.** Salt stripping, charge neutralization, tautomer canonicalization, protonation at a chosen pH, format conversion across SMILES/SDF/MOL2/PDBQT. Unglamorous and used constantly. Open Babel plus RDKit.
10. **Liability Filters.** PAINS, Brenk, NIH and toxicophore alerts from the RDKit filter catalogs, plus synthetic accessibility (SA_Score) and QED. One panel, red/amber/green, with the matched substructure highlighted on the molecule.

### 7.2 Add these too if the ten land cleanly

11. **Virtual Screening.** Batch dock a library against one target, ranked table, export. Gate hard by tier; this is the heaviest thing on the box.
12. **Scaffold Analysis.** Bemis-Murcko decomposition, R-group tables, scaffold trees across a set.
13. **Sequence Tools.** UniProt fetch, NCBI BLAST through the public API, Clustal Omega alignment through the EBI API. All free, all rate-limited, so queue and cache.
14. **Target Lookup.** ChEMBL API: known actives for a target, reported affinities, approved drugs. Free API.
15. **Community Models.** A page that runs selected open models from Hugging Face alongside yours, with the same evaluation-page treatment. This is the first brick of the "anyone can publish a tool here" vision, and it is the honest answer to "aren't you just a wrapper".

### 7.3 Tool discovery
- **Search bar** over the tool registry: name, description, tags, category. Keyboard shortcut to focus it. Fuzzy match.
- **Category filters**: predict, dock, build, analyze, search, prepare.
- Tool cards show tier gating clearly. A free user sees locked tools with what unlocks them, not a hidden menu.
- Add "related tools" and "next step" links on each tool page so a molecule flows from one tool to the next. That flow is the product.

### 7.4 Registry requirements
Every tool entry carries: id, name, slug, category, tags, short description, long description, tier gate, cost class (free / docking / bert), enabled flag, and whether Bert can call it. Bert's tool list is generated from this. Adding a tool should be one registry entry plus a handler, nothing else.

### Phase 7 checklist
- [ ] At least 10 new tools live, all CPU or free API
- [ ] Consensus docking works and is featured on the homepage
- [ ] Search bar and category filters work
- [ ] Every new tool is registered, tier-gated and metered
- [ ] Zero new recurring cost confirmed

---

## PHASE 8: Bert history, saved runs and the library

### 8.1 Conversation history
- Persist conversations. List, rename, search, delete.
- Resume a past conversation with full context.
- Export as Markdown.
- Free tier: last 3 conversations. Researcher and Lab: unlimited.

### 8.2 Saved prompts
- Save a message as a reusable prompt with named variables, for example `dock {ligand} into {pdb_id} and profile the best pose`.
- Run a saved prompt with new values in one click.
- Ship 8 to 10 starter prompts covering the common workflows.
- Free: 3 saved prompts. Researcher: 25. Lab: unlimited and shareable across the org.

### 8.3 Results library
Every tool run that produces an artifact gets saved, whether Bert ran it or the user did.

- Docking: poses, scores, the receptor and box used, and a thumbnail.
- Pharmacophore: the atom scores and the highlighted structure.
- ADMET, properties, filters: the full report.
- Conformers: the SDF.
- Everything is re-openable, re-runnable, downloadable and attachable to a Bert conversation.

**Verify docking results save correctly when Bert runs the dock, not only when the user runs it from the tool page.** That is a known gap and is the single most annoying thing to lose.

Storage gating: Free 100 MB with a 30-day retention on docking artifacts. Researcher 2 GB, kept. Lab 20 GB, shared across the org. Never hard-delete without warning. Mark over-cap items read-only and email before anything is removed.

### 8.4 Projects
Group conversations, saved runs and molecules into a named project. This is what makes a lab stay. Lab tier gets shared projects.

### Phase 8 checklist
- [ ] History persists, searchable, resumable
- [ ] Saved prompts with variables work, starters shipped
- [ ] Every tool run saves to the library, **including Bert-initiated docking**
- [ ] Storage limits enforced, nothing deleted without warning
- [ ] Projects group work and can be shared on Lab tier

---

## PHASE 9: SmileBERTa Academy

Turn `/learn` into a structured course platform. Free for now, built so a paid certificate tier can switch on later with a config change.

### 9.1 Structure

```
Course  →  Unit  →  Lesson  →  Check  →  Unit test  →  Mastery test  →  Certificate
```

- **Lesson**: a reading, with figures, and an embedded live tool where it helps.
- **Check**: 2 to 3 questions at the end of a lesson. Not graded, just feedback.
- **Unit test**: 8 to 12 questions. 80% to pass. Retakeable.
- **Mastery test**: covers the whole course, includes **practical items** that require running the real tool and entering the answer. Example: "Dock benzamidine into 3PTB and report the top score to one decimal place." The grader accepts a tolerance band and checks the user's actual run in the results library.
- **Certificate**: on passing the mastery test. A shareable page with a verification URL. People post these to LinkedIn, which is free marketing.

### 9.2 Courses to build

Start with three. Do not build ten shallow ones.

1. **Foundations of Computational Drug Discovery** (6 units). What a drug target is, what binding means, SMILES and structure formats, what a docking score does and does not tell you, drug-likeness, how to read an evaluation page. No prior knowledge assumed. This is the course a high school lab or a first-year undergrad starts with, and it is your widest funnel.
2. **Molecular Docking with AutoDock Vina** (5 units). Receptor prep, pocket finding, box definition, exhaustiveness and what it costs, reading poses, redocking validation, consensus docking, common failure modes. Practical items throughout.
3. **ADMET and Drug-Likeness** (4 units). Absorption, distribution, metabolism, excretion, toxicity. Lipinski, Veber, QED, PAINS, synthetic accessibility. What these filters catch and what they miss.

Then, as time allows: Pharmacophores from Crystal Contacts, Fragment-Based Design, Reading and Trusting ML Models in Chemistry.

### 9.3 Progress and gamification
- Progress bar per course and per unit.
- Resume where you left off.
- Streaks and completion badges. Keep this light, no points economy.
- A dashboard showing all courses, progress and earned certificates.
- Email a nudge after 7 days of inactivity mid-course. One email, with an unsubscribe.

### 9.4 Tool embedding
A lesson can embed a live tool with preloaded inputs. The student reads, then runs the real thing in the same page. The run counts against their tier limits and saves to their library like any other run. **This is the part that makes the Academy a growth engine rather than a blog**: it teaches a workflow and lands the student inside the product doing it.

### 9.5 Content authoring
- Courses live in Markdown with front matter under `content/academy/`, not in the database. Version controlled, reviewable, easy to fix.
- A build step loads them into the database on deploy.
- Questions in YAML alongside the lesson.

### 9.6 Gating
Free: the first unit of every course, so anyone can start. Researcher and Lab: everything, plus certificates. Lab admins see an instructor view with per-seat progress, which is the hook for a teaching lab buying 10 seats.

### Phase 9 checklist
- [ ] Course, unit, lesson, question schema and migrations
- [ ] Three courses written and loaded
- [ ] Checks, unit tests and mastery tests all work
- [ ] Practical items validate against real tool runs
- [ ] Progress tracking and resume work
- [ ] Certificates issue with a public verification page
- [ ] Instructor view for Lab orgs

---

## PHASE 10: Make it a business

These are not optional polish. Each one is a lever on revenue or retention.

### 10.1 Measure what matters
Build `/admin/metrics` with: signups per week, activation (ran a real tool within 24 hours), weekly active users, free-to-paid conversion, revenue, churn, cost per user, gross margin per user. Check it weekly. Bring it to the Tuesday masterclass.

### 10.2 Fix the funnel
- **Try before signup.** Let an anonymous visitor run one real tool on an example molecule before hitting a wall. The current flow asks for an account before showing value, which is the biggest leak on most early sites.
- **Onboarding.** On first login, a 3-step guided run that ends with a real result in their library inside 2 minutes.
- **Activation email.** If someone signs up and does not run anything in 24 hours, send one short email with a link to a specific example.

### 10.3 Get found
- Every tool page should rank for its own name. "AutoDock Vina online", "free ADMET prediction", "pharmacophore prediction online". Proper titles, meta descriptions, structured data, a sitemap.
- Every Academy lesson is an SEO surface. This is why the Academy is worth the build.
- Open-source the client libraries on GitHub with a link back.
- Post the model cards on Hugging Face with links to the live tools.

### 10.4 Close the loop with labs
- The lab inquiry form from Phase 2 feeds a simple CRM table. Follow up within 24 hours, every time.
- Build a one-page `/for-labs` with the group workflow, the invoice option and a booking link.
- Dr. Brah at UCLA is your distribution. Give him a referral link and an easy way to add his students.

### 10.5 Pricing discipline
- Revisit prices after 20 paying users, not before.
- Never discount by negotiation. Publish a student or academic rate if you want one, and hold it.
- Annual is where the margin and the survival are. Push it everywhere.

### 10.6 Things that will bite you
- **Fail-open metering.** Test it. An unbounded bill ends the company.
- **Your own API key in client code.** Never. Grep for it before every deploy.
- **The free tier being too generous.** Cutting it later is painful. Start tight and loosen.
- **Building the Academy before the product is solid.** Phases 1 through 8 first.
- **Promising a feature on the pricing page that does not exist.** Every row in that table must be real on the day it ships.

---

## ACCEPTANCE: do not call this done until all of these pass

- [ ] Every page loads under 2 seconds warm, no console errors, no dead controls
- [ ] Zero em dashes, zero contrast phrasing, zero banned words in the repo
- [ ] Tool counts dynamic everywhere; at least 18 tools live
- [ ] About page with headshot, live stats and the backers strip
- [ ] Measured Bert cost per message recorded and under $0.08
- [ ] Limits enforced and failing closed, verified by tests
- [ ] A real card can buy, upgrade, downgrade and cancel a subscription in test mode
- [ ] Custom domain live, old URLs redirecting
- [ ] Docking results save to the library when Bert runs them
- [ ] Three Academy courses complete with working mastery tests
- [ ] `/admin/metrics` and `/admin/costs` live
- [ ] A new user can sign up, run a tool, hit a limit, and reach checkout without confusion

---

## Order of work, if time is short

If the program starts before all of this is done, this is the priority order:

1. Phase 3 (cost) and Phase 4 (limits). You are losing money every day without them.
2. Phase 1 (audit). Broken buttons in front of a mentor cost more than missing features.
3. Phase 2 (About + Techstars) and Phase 6 (domain). This is what people see first.
4. Phase 5 (Stripe). No revenue without it.
5. Phase 7 (tools), Phase 8 (library).
6. Phase 9 (Academy) last. It is the biggest build and the least urgent.
