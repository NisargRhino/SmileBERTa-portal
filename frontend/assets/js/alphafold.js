/* AlphaFold structure lookup, coloured by per-residue confidence. */
(function () {
  const { api, esc, $, $$, toast, reportError } = SB;
  let viewer = null;
  let current = null;

  function msg(kind, html) {
    const el = $('#af-msg');
    el.className = kind === 'err' ? 'notice err' : 'notice info';
    el.innerHTML = html;
    el.classList.remove('hidden');
  }
  function clearMsg() { $('#af-msg').classList.add('hidden'); }

  // The AlphaFold colour scheme, applied per atom from the B-factor column
  // where the pLDDT lives. Colouring by confidence is the whole point: a
  // uniformly coloured model invites people to trust a disordered loop.
  function colourByPlddt(atom) {
    const b = atom.b;
    if (b >= 90) return '#0053D6';
    if (b >= 70) return '#65CBF3';
    if (b >= 50) return '#FFDB13';
    return '#FF7D45';
  }

  function render(data) {
    current = data;
    $('#af-empty').style.display = 'none';
    if (!window.$3Dmol) { msg('err', 'The 3D viewer did not load. Reload the page.'); return; }
    if (!viewer) {
      viewer = $3Dmol.createViewer($('#af-view'), { backgroundColor: '#080b14' });
    }
    viewer.clear();
    viewer.addModel(data.pdb, 'pdb');
    viewer.setStyle({}, { cartoon: { colorfunc: colourByPlddt } });
    viewer.zoomTo();
    viewer.render();

    // Confidence bands
    const bands = data.bands.map((b) => {
      const d = (data.plddt.distribution || {})[b.label] || { residues: 0, percent: 0 };
      return `<div class="band-row">
        <span class="band-dot" style="background:${esc(b.colour)}"></span>
        <span><b>${esc(b.label)}</b><br><span class="muted" style="font-size:.74rem">${esc(b.meaning)}</span></span>
        <span class="pc">${d.percent}%</span></div>`;
    }).join('');
    $('#af-bands').innerHTML = bands;
    $('#af-conf').classList.remove('hidden');

    const facts = [
      ['Protein', data.description || '–'],
      ['Gene', data.gene || '–'],
      ['Organism', data.organism || '–'],
      ['UniProt', data.accession],
      ['Residues', data.plddt.residues],
      ['Mean pLDDT', data.plddt.mean],
      ['Model version', data.model_version || '–'],
    ];
    $('#af-facts').innerHTML = facts.map(([k, v]) =>
      `<dt>${esc(k)}</dt><dd>${esc(String(v))}</dd>`).join('');
    $('#af-info').classList.remove('hidden');

    $('#af-dl').href = 'data:chemical/x-pdb;charset=utf-8,' + encodeURIComponent(data.pdb);
    $('#af-dl').setAttribute('download', data.accession + '.pdb');
    $('#af-src').href = 'https://alphafold.ebi.ac.uk/entry/' + encodeURIComponent(data.accession);
    $('#af-dl').hidden = false;
    $('#af-src').hidden = false;
  }

  async function loadStructure(accession) {
    clearMsg();
    msg('info', 'Fetching the predicted structure…');
    try {
      const data = await api('/alphafold/structure', { body: { accession }, timeout: 90000 });
      clearMsg();
      render(data);
    } catch (e) {
      await reportError(e);
      msg('err', esc(e.message || 'Could not load that structure.'));
    }
  }

  function showHits(results) {
    const panel = $('#af-hits-panel');
    if (results.length === 1 && results[0].exact) {
      panel.classList.add('hidden');
      loadStructure(results[0].accession);
      return;
    }
    $('#af-hits').innerHTML = results.map((r) => `
      <button class="hit" data-acc="${esc(r.accession)}">
        <b>${esc(r.name || r.accession)}</b>
        <span class="meta">${esc(r.gene || '')}${r.gene && r.organism ? ' · ' : ''}${esc(r.organism || '')}</span>
        <span class="acc">${esc(r.accession)}</span>
      </button>`).join('');
    panel.classList.remove('hidden');
    $$('#af-hits [data-acc]').forEach((b) =>
      b.addEventListener('click', () => loadStructure(b.dataset.acc)));
  }

  async function search() {
    const q = $('#af-q').value.trim();
    if (!q) { msg('err', 'Type a gene name, protein name or UniProt accession.'); return; }
    clearMsg();
    msg('info', 'Searching UniProt…');
    try {
      const { results } = await api('/alphafold/search', { body: { query: q }, timeout: 60000 });
      clearMsg();
      showHits(results);
    } catch (e) {
      await reportError(e);
      msg('err', esc(e.message || 'Search failed.'));
    }
  }

  $('#af-go').addEventListener('click', search);
  $('#af-q').addEventListener('keydown', (e) => { if (e.key === 'Enter') search(); });
  $$('[data-ex]').forEach((b) => b.addEventListener('click', () => {
    $('#af-q').value = b.dataset.ex;
    search();
  }));

  $('#af-save').addEventListener('click', async () => {
    if (!current) return;
    try {
      await SB.saveItem('structure', current.accession + ' (AlphaFold)', {
        source: 'alphafold',
        accession: current.accession,
        description: current.description,
        organism: current.organism,
        mean_plddt: current.plddt.mean,
        pdb: current.pdb,
      }, `AlphaFold prediction, mean pLDDT ${current.plddt.mean}`);
    } catch (e) { toast(e.message || 'Could not save', 'error'); }
  });
}());
