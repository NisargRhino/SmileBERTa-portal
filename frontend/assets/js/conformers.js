/* Conformer generation, clustering and export. */
(function () {
  const { api, esc, $, $$, toast, reportError } = SB;
  let viewer = null;
  let result = null;
  let active = 0;

  function msg(kind, text) {
    const el = $('#cf-msg');
    el.className = kind === 'err' ? 'notice err' : 'notice info';
    el.textContent = text;
    el.classList.remove('hidden');
  }
  function clearMsg() { $('#cf-msg').classList.add('hidden'); }

  function show(i) {
    if (!result || !result.conformers[i]) return;
    active = i;
    $$('#cf-list .conf-row').forEach((r, j) => r.classList.toggle('active', j === i));
    if (!window.$3Dmol) { msg('err', 'The 3D viewer did not load. Reload the page.'); return; }
    if (!viewer) viewer = $3Dmol.createViewer($('#cf-view'), { backgroundColor: '#080b14' });
    viewer.clear();
    viewer.addModel(result.conformers[i].molblock, 'sdf');
    viewer.setStyle({}, { stick: { radius: 0.16 }, sphere: { scale: 0.22 } });
    viewer.zoomTo();
    viewer.render();
  }

  function render(d) {
    result = d;
    $('#cf-empty').style.display = 'none';
    const confs = d.conformers || [];
    const energies = confs.map((c) => c.energy).filter((e) => typeof e === 'number');
    const lo = Math.min(...energies);
    const hi = Math.max(...energies);
    const span = hi - lo || 1;

    $('#cf-count').textContent = `${confs.length} kept`;
    $('#cf-list').innerHTML = confs.map((c, i) => {
      const rel = typeof c.energy === 'number' ? c.energy - lo : 0;
      const pct = typeof c.energy === 'number' ? 100 * (1 - (c.energy - lo) / span) : 0;
      return `<div class="conf-row${i === 0 ? ' active' : ''}" data-i="${i}">
        <span class="idx">#${i + 1}</span>
        <span class="bar"><i style="width:${pct.toFixed(0)}%"></i></span>
        <span class="en">${typeof c.energy === 'number' ? '+' + rel.toFixed(2) : '–'}</span>
      </div>`;
    }).join('');
    $$('#cf-list .conf-row').forEach((r) =>
      r.addEventListener('click', () => show(Number(r.dataset.i))));
    $('#cf-list-panel').classList.remove('hidden');

    $('#cf-note').textContent = `Energies are relative to the lowest conformer, in kcal/mol, `
      + `from ${d.forcefield || 'the force field'}. Generated ${d.requested || confs.length}, `
      + `kept ${confs.length} after clustering by RMSD.`;
    $('#cf-acts').classList.remove('hidden');

    const sdf = confs.map((c) => c.molblock + '\n$$$$\n').join('');
    const dl = $('#cf-dl');
    dl.href = 'data:chemical/x-mdl-sdfile;charset=utf-8,' + encodeURIComponent(sdf);
    dl.setAttribute('download', 'conformers.sdf');
    $('#cf-dock').href = 'docking?smiles=' + encodeURIComponent(d.smiles || $('#cf-smiles').value.trim());
    dl.hidden = false;
    $('#cf-dock').hidden = false;

    show(0);
  }

  async function generate() {
    const smiles = $('#cf-smiles').value.trim();
    if (!smiles) { msg('err', 'Type or pick a SMILES string.'); return; }
    clearMsg();
    msg('info', 'Embedding and minimising…');
    try {
      const d = await api('/conformers', {
        body: { smiles, n_confs: Number($('#cf-n').value) || 10,
                forcefield: $('#cf-ff').value },
        timeout: 180000,
      });
      clearMsg();
      render(d);
    } catch (e) {
      await reportError(e);
      msg('err', e.message || 'Could not generate conformers.');
    }
  }

  $('#cf-go').addEventListener('click', generate);
  $('#cf-smiles').addEventListener('keydown', (e) => { if (e.key === 'Enter') generate(); });
  $$('[data-ex]').forEach((b) => b.addEventListener('click', () => {
    $('#cf-smiles').value = b.dataset.ex; generate();
  }));

  $('#cf-save').addEventListener('click', async () => {
    if (!result) return;
    try {
      const c = result.conformers[active];
      await SB.saveItem('molecule', $('#cf-smiles').value.trim(), {
        smiles: $('#cf-smiles').value.trim(), source: 'conformers',
        conformer_count: result.conformers.length,
        forcefield: result.forcefield, energy: c && c.energy,
        molblock: c && c.molblock,
      }, `Conformer ${active + 1} of ${result.conformers.length}`);
    } catch (e) { toast(e.message || 'Could not save', 'error'); }
  });

  const pre = SB.param('smiles');
  if (pre) { $('#cf-smiles').value = pre; generate(); }
}());
