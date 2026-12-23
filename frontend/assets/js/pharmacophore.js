/* Pharmacophore Predictor: per-atom interactions, trained on crystal contacts.
 *
 * The page has one job beyond showing numbers: make it impossible to mistake
 * the pose-free answer for the site-specific one. They are different claims and
 * only one of them is about a particular protein. */
(function () {
  const { $, $$, api, esc, toast, download, depict, saveItem, library } = SB;

  const EXAMPLES = [
    ['Benzamidine in trypsin', 'NC(=N)c1ccccc1', '3PTB'],
    ['Donepezil in AChE', 'COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2', '4EY7'],
    ['Aspirin (no pocket)', 'CC(=O)Oc1ccccc1C(=O)O', ''],
    ['Imatinib (no pocket)', 'Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1', ''],
  ];

  let result = null;

  $('#examples').innerHTML = EXAMPLES
    .map(([n, s, p], i) => `<button class="chip" data-i="${i}">${esc(n)}</button>`).join('');
  $$('#examples .chip').forEach((b) => b.addEventListener('click', () => {
    const [, smi, pdb] = EXAMPLES[+b.dataset.i];
    $('#smi').value = smi;
    $('#pdb').value = pdb;
    run();
  }));

  // ── Availability ──────────────────────────────────────────────────────────
  // The model is a large file and may not be on every host. Rather than let a
  // prediction fail with a 503 after the user has typed something, the page
  // asks first and says plainly when it is not there.
  async function checkStatus() {
    try {
      const s = await api('/pharmacophore/status', { timeout: 120000, retries: 1 });
      $('#loading').hidden = true;
      if (!s.available) {
        $('#unavailable').hidden = false;
        $('#unavailable-msg').innerHTML =
          `<b>The pharmacophore model is not loaded on this server.</b>
           <div style="margin-top:7px">${esc(s.reason || '')}</div>`;
        return null;
      }
      $('#tool').hidden = false;
      return s;
    } catch (e) {
      $('#loading').hidden = true;
      $('#unavailable').hidden = false;
      $('#unavailable-msg').textContent =
        'Could not reach the API (' + (e.message || 'network error') + '). '
        + 'If the service was asleep, reloading usually works.';
      return null;
    }
  }

  let status = null;
  checkStatus().then((s) => { status = s; if (s) { loadAccuracy(); checkReverse(); } });

  // ── Accuracy, shown before anything is typed ──────────────────────────────
  // Every figure is paired with what predicting nothing would score. About 30%
  // of ligand atoms interact, so silence scores ~70% per-atom accuracy; a
  // number shown on its own would read as a result when it is not one.
  async function loadAccuracy() {
    let a;
    try { a = await api('/pharmacophore/accuracy'); } catch (e) { return; }
    if (!a || !a.available) return;
    const regime = a.regimes.unseen_protein || Object.values(a.regimes)[0];
    if (!regime) return;

    const pct = (v) => (v == null ? '–' : `${(v * 100).toFixed(1)}%`);
    const cards = [
      { n: pct(regime.mean_topk_rate),
        l: 'of the truly interacting atoms found, taking as many atoms as that ligand really has',
        vs: `chance ≈ ${pct(0.3)}, and this metric cannot go below the base rate`,
        weak: regime.mean_topk_rate != null && regime.mean_topk_rate < 0.45 },
      { n: pct(regime.at_least_half_right),
        l: 'of ligands where at least half the interacting atoms were found',
        vs: 'per molecule, not per atom' },
      { n: pct(regime.mean_jaccard),
        l: 'mean overlap between the predicted atom set and the true one',
        vs: 'partial credit; 1.0 would be exact' },
      { n: pct(regime.exact_match_rate),
        l: 'of ligands where the predicted atom set was exactly right',
        vs: 'strictest reading: one atom wrong fails it',
        weak: true },
      { n: pct(regime.mean_per_atom_accuracy),
        l: 'per-atom accuracy',
        vs: `predicting nothing scores ${pct(regime.predict_nothing_accuracy)}` },
    ];
    $('#accuracy-scores').innerHTML = cards.map((c) => `
      <div class="score${c.weak ? ' weak' : ''}">
        <span class="n">${esc(c.n)}</span>
        <span class="l">${esc(c.l)}</span>
        <span class="vs">${esc(c.vs)}</span>
      </div>`).join('');
    $('#accuracy-regime').textContent =
      `${Number(regime.molecules_with_interactions || 0).toLocaleString()} held-out ligands · unseen proteins`;
    $('#accuracy-caveat').textContent = a.caveat || '';
    $('#accuracy-panel').hidden = false;
  }

  // ── Tabs ──────────────────────────────────────────────────────────────────
  function tab(which) {
    const fwd = which === 'forward';
    $('#tab-forward').setAttribute('aria-selected', String(fwd));
    $('#tab-reverse').setAttribute('aria-selected', String(!fwd));
    $('#panel-forward').hidden = !fwd;
    $('#panel-reverse').hidden = fwd;
  }
  $('#tab-forward').addEventListener('click', () => tab('forward'));
  $('#tab-reverse').addEventListener('click', () => tab('reverse'));

  // ── Reverse: pocket → fragments ───────────────────────────────────────────
  const REV_EXAMPLES = [
    ['Trypsin (3PTB)', '3PTB'],
    ['Acetylcholinesterase (4EY7)', '4EY7'],
    ['HIV-1 protease (1HSG)', '1HSG'],
  ];
  let reverseResult = null;

  async function checkReverse() {
    // The reverse model is a separate checkpoint and may be absent while the
    // forward one is present, so the page has to ask. It used to ask by
    // posting an empty request to the metered /pharmacophore/fragments and
    // matching the wording of the error, which charged the visitor one
    // prediction call for opening the page and broke if the message was ever
    // reworded. /pharmacophore/reverse/status is free and answers directly.
    let st = null;
    try { st = await api('/pharmacophore/reverse/status', { method: 'GET' }); }
    catch (e) { /* server unreachable: the status pill already says so */ }
    if (st && st.available === false) {
      $('#reverse-unavailable').hidden = false;
      $('#reverse-unavailable-msg').innerHTML =
        `<b>The pocket → fragment model is not loaded on this server.</b>
         <div style="margin-top:7px">${esc(st.reason || 'No trained reverse model on this host.')}</div>`;
      return;
    }
    if (!st) return;   // unknown: show nothing rather than a dead form
    $('#reverse-tool').hidden = false;
    $('#rev-examples').innerHTML = REV_EXAMPLES
      .map(([n], i) => `<button class="chip" data-i="${i}">${esc(n)}</button>`).join('');
    $$('#rev-examples .chip').forEach((b) => b.addEventListener('click', () => {
      $('#rev-pdb').value = REV_EXAMPLES[+b.dataset.i][1];
      runReverse();
    }));
  }

  async function runReverse() {
    const pdb = $('#rev-pdb').value.trim();
    if (!pdb) { toast('Enter a PDB entry'); return; }
    const btn = $('#rev-run');
    btn.disabled = true; btn.textContent = 'Ranking…';
    try {
      reverseResult = await api('/pharmacophore/fragments',
        { body: { pdb_id: pdb, top: 15, dark: true }, timeout: 180000 });
      renderReverse();
      $('#rev-out').hidden = false;
    } catch (e) {
      toast(e.message || 'Retrieval failed');
    } finally {
      btn.disabled = false; btn.textContent = 'Rank fragments';
    }
  }

  function renderReverse() {
    const r = reverseResult;
    const m = r.model || {};

    $('#rev-claim').innerHTML =
      `<b>Retrieval, not design</b>${esc(r.interpretation || '')}`;

    $('#rev-summary').innerHTML = [
      ['Pocket residues', r.n_pocket_residues],
      ['Pocket delimited by', r.pocket_defined_by || '–'],
      ['Fragment vocabulary', r.vocabulary_size],
    ].map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><b>${esc(String(v))}</b></div>`).join('');

    const bits = [];
    if (m.trained_on_complexes) bits.push(`Fitted on ${Number(m.trained_on_complexes).toLocaleString()} crystal complexes.`);
    if (m.recall_at_10 != null && m.prior_recall_at_10 != null) {
      bits.push(`On held-out proteins, <code>${esc(String(m.recall_at_10))}</code> of a site's true fragments appear in the top 10. Ranking fragments by how common they are, ignoring the pocket entirely, scores <code>${esc(String(m.prior_recall_at_10))}</code>, so the pocket is worth about <code>${esc(String(m.beats_prior_by))}</code>.`);
    }
    bits.push(`That margin is the honest measure here. Benzene is in a great many pockets, so a model can look strong while using nothing about the protein.`);
    bits.push(`On sites whose protein <em>and</em> chemistry are both new, the pocket adds nothing measurable. It generalises to new members of familiar families, not to novel ones.`);
    $('#rev-provenance').innerHTML = bits.map((b) => `<div style="margin-bottom:7px">${b}</div>`).join('');

    $('#rev-count').textContent = `top ${r.fragments.length} of ${r.vocabulary_size}`;
    refreshLibrary();
    $('#rev-frags').innerHTML = r.fragments.map((f) => {
      const drivers = (f.driven_by || []).map((d) =>
        `<span class="driver ${d.effect > 0 ? 'up' : 'down'}">${esc(d.residue)} ${d.effect > 0 ? '+' : ''}${d.effect.toFixed(3)}</span>`).join('');
      return `<div class="frag">
        <div class="frag-svg">${f.svg || ''}</div>
        <div class="frag-main">
          <div class="row" style="justify-content:space-between;gap:10px;align-items:baseline">
            <span class="frag-smi">${esc(f.smiles)}</span>
            <span class="frag-score">${f.score.toFixed(3)}</span>
          </div>
          <div class="bar" style="margin-top:6px"><i style="width:${Math.round(f.score * 100)}%"></i></div>
          ${drivers ? `<div class="drivers">${drivers}</div>` : ''}
        </div>
        <button class="btn btn-sm" data-add="${r.fragments.indexOf(f)}"
                data-smiles="${esc(f.smiles)}">+ Library</button>
      </div>`;
    }).join('');
  }
  $('#rev-run').addEventListener('click', runReverse);
  $('#rev-pdb').addEventListener('keydown', (e) => { if (e.key === 'Enter') runReverse(); });

  // ── Predict ───────────────────────────────────────────────────────────────
  async function run() {
    const smiles = $('#smi').value.trim();
    if (!smiles) { toast('Enter a SMILES string'); return; }
    const pdb = $('#pdb').value.trim();
    const btn = $('#run');
    btn.disabled = true; btn.textContent = 'Predicting…';
    try {
      result = await api('/pharmacophore',
        // dark: true matches what core.js sends to /depict -- the default
        // draws black bonds, which vanish against this theme.
        { body: { smiles, pdb_id: pdb || undefined, dark: true },
          timeout: 180000 });
      render();
      $('#out').hidden = false;
    } catch (e) {
      toast(e.message || 'Prediction failed');
    } finally {
      btn.disabled = false; btn.textContent = 'Predict';
    }
  }
  $('#run').addEventListener('click', run);
  $('#smi').addEventListener('keydown', (e) => { if (e.key === 'Enter') run(); });
  $('#pdb').addEventListener('keydown', (e) => { if (e.key === 'Enter') run(); });

  // ── Render ────────────────────────────────────────────────────────────────
  function render() {
    const r = result;

    // Which claim is this? Stated before any number, in the server's own words.
    const claim = $('#claim');
    claim.classList.toggle('specific', !!r.used_pocket);
    claim.innerHTML = r.used_pocket
      ? `<b>Site-specific prediction</b>Using the crystallised pose, so these
         interactions are predicted for this binding site in particular.`
      : `<b>Ligand-only prediction</b>No pocket was supplied, so this says which
         atoms of this molecule tend to make interactions, not which atoms bind
         any particular protein. Add a PDB entry where this molecule is bound
         for a site-specific answer.`;

    // Shown, not swallowed: the server may have matched by connectivity and
    // predicted the crystal ligand's stereoisomer instead of what was typed.
    const note = $('#stereo-note');
    if (note) {
      note.hidden = !r.stereo_note;
      note.textContent = r.stereo_note || '';
    }
    $('#depict').innerHTML = r.svg || '';
    $('#summary').innerHTML = [
      ['Heavy atoms', r.n_heavy_atoms],
      ['Predicted binding atoms', r.pharmacophore_atoms.length],
      ['Pocket used', r.used_pocket ? 'yes' : 'no'],
    ].map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><b>${esc(String(v))}</b></div>`).join('');

    // Provenance: the model's own recorded metrics, not copy written here.
    const m = r.model || {};
    const bits = [];
    if (m.trained_on_complexes) bits.push(`Trained on ${Number(m.trained_on_complexes).toLocaleString()} crystal complexes.`);
    if (m.test_macro_auc != null) bits.push(`Held-out macro AUC <code>${esc(String(m.test_macro_auc))}</code> across interaction types.`);
    if (m.ablation_delta != null) {
      bits.push(`Removing the pocket costs <code>${esc(String(m.ablation_delta))}</code> macro AUC against an identical control, which is how we check the protein is being used at all.`);
    }
    if (m.ligand_only_macro_auc != null) {
      bits.push(`Without the pocket the same architecture reaches <code>${esc(String(m.ligand_only_macro_auc))}</code>, at identical parameter count and schedule, so the difference is the conditioning and not capacity.`);
    }
    bits.push(`Interactions are typed from crystal geometry, so a high score means "atoms like this one, in sites like this one, were observed making this contact".`);
    // Read from the checkpoint, never written here: a number typed into this
    // file would quietly outlive the model it described.
    if (m.rule_baseline_macro_auc != null) {
      bits.push(`Given a pose, much of this task is determined by geometry: hand-written rules reproducing the label definitions, <b>with nothing fitted</b>, reach <code>${esc(String(m.rule_baseline_macro_auc))}</code> macro AUC. Judge the model against that figure, not against zero.`);
    }
    $('#provenance').innerHTML = bits.map((b) => `<div style="margin-bottom:7px">${b}</div>`).join('');

    // Only when a pose was used: a ligand-only answer has no structure
    // behind it and showing one would imply otherwise.
    showStructure(r.used_pocket ? (r.pdb_id || $('#pdb').value.trim().toUpperCase()) : null,
                  r.comp_id);

    const atoms = r.per_atom.slice().sort((a, b) => b.score - a.score);
    $('#count').textContent = `${r.pharmacophore_atoms.length} of ${r.n_heavy_atoms} atoms above threshold`;
    $('#atoms').innerHTML = atoms.map((a) => {
      const types = Object.entries(a.interactions)
        .sort((x, y) => y[1] - x[1])
        .map(([t, p]) => `<span class="type">${esc(t)} ${p.toFixed(2)}</span>`).join('');
      return `<div class="atom">
        <div class="atom-top">
          <span class="atom-id">atom ${a.atom} · ${esc(a.element)}</span>
          <span class="atom-score">${a.score.toFixed(3)}</span>
        </div>
        <div class="bar"><i style="width:${Math.round(a.score * 100)}%"></i></div>
        ${types ? `<div class="types">${types}</div>` : ''}
      </div>`;
    }).join('');
  }


  // ── Crystal structure ─────────────────────────────────────────────────────
  // Fetched from RCSB by the browser rather than proxied through the API. A
  // structure file can be tens of megabytes and the API has 512 MB; routing
  // it through the server is how the pharmacophore route took the service
  // down once already. The viewer is also only built when a pose was actually
  // used -- without one there is no structure to show.
  let viewer = null;

  async function showStructure(pdbId, compId) {
    const panel = $('#structure-3d-panel');
    if (!pdbId) { panel.hidden = true; return; }
    panel.hidden = false;
    $('#struct-label').textContent = compId ? `${pdbId} · ${compId}` : pdbId;
    const host = $('#viewer3d');
    host.innerHTML = '<div class="empty" style="padding:28px"><span class="spinner"></span>'
                   + '<div style="margin-top:10px">Loading ' + esc(pdbId) + '…</div></div>';
    let text;
    try {
      const res = await fetch(`https://files.rcsb.org/download/${encodeURIComponent(pdbId)}.pdb`);
      if (!res.ok) throw new Error('RCSB returned ' + res.status);
      text = await res.text();
    } catch (e) {
      host.innerHTML = `<div class="empty" style="padding:28px">Could not load ${esc(pdbId)} from RCSB (${esc(e.message || 'network error')}).</div>`;
      return;
    }
    try {
      viewer = SB.viewer3d(host);
      viewer.addModel(text, 'pdb');
      viewer.setStyle({}, { cartoon: { color: '#3b4a63', opacity: 0.85 } });
      const ligSel = compId ? { resn: compId } : { hetflag: true, bonds: 1 };
      // The ligand in colour, so the thing being predicted is obvious.
      viewer.setStyle(ligSel, { stick: { radius: 0.2, colorscheme: 'Jmol' } });
      // Residues near it: the pocket the model actually read.
      viewer.setStyle({ within: { distance: 6.5, sel: ligSel }, hetflag: false },
                      { line: { colorscheme: 'Jmol' },
                        cartoon: { color: '#7c9cc4', opacity: 0.9 } });
      viewer.zoomTo(ligSel);
      viewer.render();
      viewer.zoom(0.75);
    } catch (e) {
      host.innerHTML = `<div class="empty" style="padding:28px">Could not render the structure (${esc(e.message || 'viewer error')}).</div>`;
    }
  }

  // ── Export ────────────────────────────────────────────────────────────────
  $('#csv').addEventListener('click', () => {
    if (!result) return;
    const rows = [['atom', 'element', 'score', 'interactions']];
    result.per_atom.forEach((a) => rows.push([
      a.atom, a.element, a.score,
      Object.entries(a.interactions).map(([t, p]) => `${t}:${p}`).join(' '),
    ]));
    download('pharmacophore.csv', rows.map((r) => r.join(',')).join('\n'));
  });

  // saveItem is (kind, defaultName, data, summary) -- four arguments. This
  // previously passed an object as the name, so the save silently did the
  // wrong thing.
  $('#save').addEventListener('click', () => {
    if (!result) return;
    const where = result.used_pocket
      ? `site-specific${result.pdb_id ? ' · ' + result.pdb_id : ''}`
      : 'ligand-only';
    saveItem('fragment', `Pharmacophore · ${result.smiles.slice(0, 28)}`, {
      smiles: result.smiles,
      used_pocket: result.used_pocket,
      pharmacophore_atoms: result.pharmacophore_atoms,
      per_atom: result.per_atom,
      model: result.model,
    }, `${result.pharmacophore_atoms.length} of ${result.n_heavy_atoms} atoms · ${where}`);
  });


  // Which fragments are already in the library, so each row can say so.
  // Without this the only feedback was a toast that vanished: after "Top 5 to
  // library" nothing on the rows changed, so there was no way to tell which
  // five had been added, or that each row had its own button at all.
  let inLibrary = new Set();

  async function refreshLibrary() {
    try {
      const lib = await library.list();
      inLibrary = new Set((lib || []).map((f) => f.smiles));
    } catch (e) {
      inLibrary = new Set();
    }
    markLibraryState();
  }

  function markLibraryState() {
    $$('#rev-frags [data-add]').forEach((btn) => {
      const saved = inLibrary.has(btn.dataset.smiles);
      btn.classList.toggle('saved', saved);
      btn.textContent = saved ? '\u2713 In library' : '+ Library';
      btn.disabled = saved;
      btn.title = saved
        ? 'Already in your fragment library'
        : 'Add this fragment to your library for linking';
    });
    const el = $('#rev-lib-count');
    if (el) {
      const here = (reverseResult ? reverseResult.fragments : [])
        .filter((f) => inLibrary.has(f.smiles)).length;
      el.textContent = here
        ? here + ' of these saved \u00b7 ' + inLibrary.size + ' in your library'
        : inLibrary.size + ' in your library';
    }
  }

  // ── Saving fragments for linking ──────────────────────────────────────────
  // SB.library is what the Fragment Linking page reads, so a fragment added
  // here shows up there ready to be combined. That is the whole point of
  // retrieving fragments for a pocket: pick several, link them, dock the
  // result.
  async function addToLibrary(smiles, score) {
    try {
      await library.add(smiles, { source: 'pharmacophore pocket retrieval', score });
      inLibrary.add(smiles);
      markLibraryState();
      toast('Added \u2014 now available on Fragment Linking', 'ok');
    } catch (e) {
      // "Already in library" is a success from the user's point of view.
      if (/already/i.test(e.message || '')) {
        inLibrary.add(smiles);
        markLibraryState();
        toast('Already in your library', 'ok');
      } else {
        toast(e.message || 'Could not add', 'error');
      }
    }
  }

  $('#rev-frags').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-add]');
    if (!btn || !reverseResult) return;
    const f = reverseResult.fragments[+btn.dataset.add];
    if (f) addToLibrary(f.smiles, f.score);
  });

  $('#rev-add-all').addEventListener('click', async () => {
    if (!reverseResult) return;
    const addAllBtn = $('#rev-add-all');
    addAllBtn.disabled = true;
    const top = reverseResult.fragments.slice(0, 5);
    let added = 0, skipped = 0;
    for (const f of top) {
      try {
        await library.add(f.smiles, { source: 'pharmacophore pocket retrieval', score: f.score });
        added++;
      } catch (e) {
        skipped++;   // already present is the usual reason
      }
      inLibrary.add(f.smiles);
      markLibraryState();        // row by row, so the effect is visible
    }
    addAllBtn.disabled = false;
    toast(added
      ? `Added ${added} fragment${added === 1 ? '' : 's'}`
        + (skipped ? `, ${skipped} already there` : '')
        + '. Open Fragment Linking to combine them'
      : 'All five were already in your library', 'ok');
  });

  $('#rev-csv').addEventListener('click', () => {
    if (!reverseResult) return;
    const rows = [['rank', 'smiles', 'score', 'driven_by']];
    reverseResult.fragments.forEach((f) => rows.push([
      f.rank, f.smiles, f.score,
      (f.driven_by || []).map((d) => `${d.residue}:${d.effect}`).join(' '),
    ]));
    download(`fragments-${reverseResult.pdb_id || 'pocket'}.csv`,
             rows.map((r) => r.join(',')).join('\n'));
  });

  $('#rev-save').addEventListener('click', () => {
    if (!reverseResult) return;
    saveItem('fragment', `Pocket fragments · ${reverseResult.pdb_id || 'pocket'}`, {
      pdb_id: reverseResult.pdb_id,
      pocket_defined_by: reverseResult.pocket_defined_by,
      fragments: reverseResult.fragments,
      model: reverseResult.model,
    }, `top ${reverseResult.fragments.length} of ${reverseResult.vocabulary_size} fragments`);
  });
})();
