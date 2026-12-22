/* Target lookup over ChEMBL, and sequences over UniProt. */
(function () {
  const { api, esc, $, $$, toast } = SB;

  function msg(sel, kind, text) {
    const n = $(sel);
    n.className = kind === 'err' ? 'notice err' : 'notice info';
    n.textContent = text;
    n.classList.remove('hidden');
  }
  const clear = (sel) => $(sel).classList.add('hidden');

  function setTab(name) {
    $$('[data-tab]').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
    $('#pane-target').hidden = name !== 'target';
    $('#pane-sequence').hidden = name !== 'sequence';
    $('#pane-align').hidden = name !== 'align';
  }

  // ── Targets ───────────────────────────────────────────────────────────

  async function search() {
    const q = $('#tg-q').value.trim();
    if (!q) { toast('Enter a target to search for', 'error'); return; }
    const btn = $('#tg-search');
    btn.disabled = true;
    msg('#tg-msg', 'info', 'Searching ChEMBL…');
    $('#tg-acts').classList.add('hidden');
    $('#tg-drugs').classList.add('hidden');
    try {
      const d = await api('/targets/search', { body: { query: q, limit: 10 } });
      clear('#tg-msg');
      if (!d.targets.length) {
        msg('#tg-msg', 'info', `ChEMBL has no target matching "${q}".`);
        $('#tg-results').classList.add('hidden');
        return;
      }
      $('#tg-results').classList.remove('hidden');
      $('#tg-table').innerHTML = `
        <table class="t">
          <thead><tr><th>ChEMBL ID</th><th>Name</th><th>Gene</th><th>Organism</th>
            <th>Type</th><th>UniProt</th></tr></thead>
          <tbody>${d.targets.map((t) => `
            <tr class="target-row" data-id="${esc(t.chembl_id)}">
              <td class="mono">${esc(t.chembl_id)}</td>
              <td>${esc(t.name || '–')}</td>
              <td class="mono">${esc(t.gene || '–')}</td>
              <td>${esc(t.organism || '–')}</td>
              <td style="font-size:.76rem;color:var(--faint)">${esc(t.type || '–')}</td>
              <td class="mono">${esc(t.accession || '–')}</td>
            </tr>`).join('')}
          </tbody>
        </table>`;
      $$('#tg-table .target-row').forEach((row) => {
        row.addEventListener('click', () => loadTarget(row.dataset.id));
      });
      if (d.targets.length) loadTarget(d.targets[0].chembl_id);
    } catch (e) {
      msg('#tg-msg', 'err', e.message || 'Could not reach ChEMBL.');
    } finally {
      btn.disabled = false;
    }
  }

  async function loadTarget(id) {
    msg('#tg-msg', 'info', `Loading ${id}…`);
    try {
      const d = await api('/targets/activities', { body: { chembl_id: id, limit: 60 } });
      clear('#tg-msg');
      $('#tg-acts').classList.remove('hidden');
      $('#tg-acts-n').textContent =
        `${d.count} in nM for ${id}` +
        (d.skipped_non_nm ? ` · ${d.skipped_non_nm} in other units left out` : '') +
        (d.implausible_n ? ` · ${d.implausible_n} flagged` : '');
      $('#tg-acts-table').innerHTML = d.count ? `
        <table class="t">
          <thead><tr><th>Molecule</th><th>Type</th><th>Potency</th><th>pChEMBL</th>
            <th>Assay</th></tr></thead>
          <tbody>${d.activities.map((a) => `
            <tr>
              <td class="mono">${esc(a.molecule_chembl_id || '–')}</td>
              <td>${esc(a.relation || '')}${esc(a.type || '')}</td>
              <td class="mono ${a.implausible ? 'flagged' : ''}">${esc(a.value_display)}${
                a.implausible ? '<div class="flag-note">implausible</div>' : ''}</td>
              <td class="mono">${esc(a.pchembl || '–')}</td>
              <td style="font-size:.76rem;color:var(--muted)">${esc(a.assay_description || '–')}</td>
            </tr>`).join('')}
          </tbody>
        </table>` : '<p class="muted">No potencies in nM are recorded against this target.</p>';
      $('#tg-acts-note').textContent =
        `${d.basis} ${d.caveat}` + (d.implausible_n ? ` ${d.implausible_note}` : '');
      loadDrugs(id);
    } catch (e) {
      msg('#tg-msg', 'err', e.message || 'Could not load that target.');
    }
  }

  async function loadDrugs(id) {
    try {
      const d = await api('/targets/drugs', { body: { chembl_id: id, limit: 30 } });
      if (!d.count) { $('#tg-drugs').classList.add('hidden'); return; }
      $('#tg-drugs').classList.remove('hidden');
      $('#tg-drugs-table').innerHTML = `
        <table class="t">
          <thead><tr><th>Molecule</th><th>Mechanism</th><th>Action</th></tr></thead>
          <tbody>${d.mechanisms.map((m) => `
            <tr><td class="mono">${esc(m.molecule_chembl_id || '–')}</td>
                <td>${esc(m.mechanism || '–')}</td>
                <td style="font-size:.78rem">${esc(m.action || '–')}</td></tr>`).join('')}
          </tbody>
        </table>`;
      $('#tg-drugs-note').textContent = d.note;
    } catch (e) {
      $('#tg-drugs').classList.add('hidden');
    }
  }

  // ── Sequence ──────────────────────────────────────────────────────────

  async function fetchSeq() {
    const acc = $('#sq-acc').value.trim();
    if (!acc) { toast('Enter a UniProt accession', 'error'); return; }
    const btn = $('#sq-fetch');
    btn.disabled = true;
    msg('#sq-msg', 'info', 'Fetching from UniProt…');
    try {
      const d = await api('/sequence', { body: { accession: acc } });
      clear('#sq-msg');
      $('#sq-out').classList.remove('hidden');
      const p = d.properties;
      $('#sq-kv').innerHTML = [
        ['Accession', d.accession], ['Gene', d.gene || '–'],
        ['Length', `${d.length} aa`],
        ['Mass', `${Math.round(p.molecular_weight / 1000)} kDa`],
        ['GRAVY', p.gravy],
        ['Reviewed', d.reviewed ? 'Swiss-Prot' : 'TrEMBL'],
      ].map(([k, v]) => `<div><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join('');

      $('#sq-seq').textContent = d.sequence;
      const fasta = `>${d.accession} ${d.name || ''} ${d.organism || ''}\n` +
        (d.sequence.match(/.{1,60}/g) || []).join('\n') + '\n';
      const dl = $('#sq-dl');
      dl.href = 'data:text/plain;charset=utf-8,' + encodeURIComponent(fasta);
      dl.download = `${d.accession}.fasta`;
      dl.hidden = false;

      $('#sq-feat-n').textContent = `${d.features.length} shown of ${d.feature_n}`;
      $('#sq-feats').innerHTML = d.features.length ? `
        <table class="t">
          <thead><tr><th>Type</th><th>From</th><th>To</th><th>Description</th></tr></thead>
          <tbody>${d.features.map((f) => `
            <tr><td>${esc(f.type || '–')}</td><td class="mono">${esc(f.start ?? '–')}</td>
                <td class="mono">${esc(f.end ?? '–')}</td>
                <td style="font-size:.78rem;color:var(--muted)">${esc(f.description || '–')}</td></tr>`).join('')}
          </tbody>
        </table>` : '<p class="muted">No features are annotated.</p>';
      $('#sq-basis').textContent = `${p.basis} Fetched from ${d.source} at ${d.fetched_at}.`;

      // Offer it straight to the aligner, which is the common next step.
      if (!$('#al-a').value.trim()) $('#al-a').value = d.sequence;
      else if (!$('#al-b').value.trim()) $('#al-b').value = d.sequence;
    } catch (e) {
      msg('#sq-msg', 'err', e.message || 'Could not fetch that entry.');
      $('#sq-out').classList.add('hidden');
    } finally {
      btn.disabled = false;
    }
  }

  // A sequence copied out of a paper has no accession, so the properties are
  // reachable without going through UniProt at all.
  async function rawProps() {
    const seq = $('#sq-raw').value.trim();
    if (!seq) { toast('Paste a sequence first', 'error'); return; }
    const btn = $('#sq-props');
    btn.disabled = true;
    msg('#sq-msg', 'info', 'Computing…');
    try {
      const p = await api('/sequence/properties', { body: { sequence: seq } });
      clear('#sq-msg');
      $('#sq-raw-out').classList.remove('hidden');
      $('#sq-raw-n').textContent =
        `${p.counted} residues counted of ${p.length}`;
      $('#sq-raw-kv').innerHTML = [
        ['Length', `${p.length} aa`],
        ['Mass', `${p.molecular_weight.toLocaleString('en-US')} Da`],
        ['GRAVY', p.gravy],
        ['Hydrophobic', `${(p.classes.hydrophobic || {}).percent ?? 0}%`],
        ['Acidic', `${(p.classes.acidic || {}).percent ?? 0}%`],
        ['Basic', `${(p.classes.basic || {}).percent ?? 0}%`],
      ].map(([k, v]) => `<div><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join('');
      $('#sq-raw-note').textContent = [p.note, p.basis].filter(Boolean).join(' ');
      if (!$('#al-a').value.trim()) $('#al-a').value = seq;
    } catch (e) {
      msg('#sq-msg', 'err', e.message || 'Could not read that sequence.');
      $('#sq-raw-out').classList.add('hidden');
    } finally {
      btn.disabled = false;
    }
  }

  // ── Alignment ─────────────────────────────────────────────────────────

  function wrapAlignment(d, width) {
    const out = [];
    for (let i = 0; i < d.length; i += width) {
      out.push(`A ${String(i + 1).padStart(5)} ${d.alignment_a.slice(i, i + width)}`);
      out.push(`        ${d.midline.slice(i, i + width)}`);
      out.push(`B ${String(i + 1).padStart(5)} ${d.alignment_b.slice(i, i + width)}`);
      out.push('');
    }
    return out.join('\n');
  }

  async function align() {
    const a = $('#al-a').value.trim();
    const b = $('#al-b').value.trim();
    if (!a || !b) { toast('Both sequences are needed', 'error'); return; }
    const btn = $('#al-run');
    btn.disabled = true;
    msg('#al-msg', 'info', 'Aligning…');
    try {
      const d = await api('/sequence/align', { body: { a, b } });
      clear('#al-msg');
      $('#al-out').classList.remove('hidden');
      $('#al-summary').textContent =
        `${d.percent_identity}% identity over ${d.aligned_columns} aligned columns · ` +
        `${d.gaps} gaps · score ${d.score}`;
      $('#al-view').textContent = wrapAlignment(d, 60);
      $('#al-caveat').textContent = `${d.method} ${d.caveat}`;
    } catch (e) {
      msg('#al-msg', 'err', e.message || 'Could not align those sequences.');
      $('#al-out').classList.add('hidden');
    } finally {
      btn.disabled = false;
    }
  }

  $$('[data-tab]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
  $('#tg-search').addEventListener('click', search);
  $('#tg-q').addEventListener('keydown', (e) => { if (e.key === 'Enter') search(); });
  $('#sq-fetch').addEventListener('click', fetchSeq);
  $('#sq-props').addEventListener('click', rawProps);
  $('#sq-acc').addEventListener('keydown', (e) => { if (e.key === 'Enter') fetchSeq(); });
  $('#al-run').addEventListener('click', align);

  const acc = SB.param('accession');
  if (acc) { setTab('sequence'); $('#sq-acc').value = acc; fetchSeq(); }
})();
