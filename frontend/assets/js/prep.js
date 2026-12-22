/* Standardisation with a per-step report, plus format conversion. */
(function () {
  const { api, esc, $, $$, toast, copy, reportError } = SB;
  let current = null;

  function msg(kind, text) {
    const el = $('#prep-msg');
    el.className = kind === 'err' ? 'notice err' : 'notice info';
    el.textContent = text;
    el.classList.remove('hidden');
  }
  function clearMsg() { $('#prep-msg').classList.add('hidden'); }

  function steps() {
    const s = [];
    if ($('#st-salts').checked) { s.push('salts'); s.push('fragments'); }
    if ($('#st-charges').checked) s.push('charges');
    if ($('#st-taut').checked) s.push('tautomer');
    return s;
  }

  function render(d) {
    current = d;
    $('#prep-in').textContent = d.input;
    $('#prep-result').textContent = d.output;
    const badge = $('#prep-changed');
    badge.textContent = d.changed ? 'changed' : 'already clean';
    badge.className = 'badge ' + (d.changed ? 'badge-amber' : 'badge-green');

    $('#prep-steps').innerHTML = d.steps.map((s) => `
      <div class="step ${s.changed ? '' : 'unchanged'}">
        <span class="mark">${s.changed ? '●' : '○'}</span>
        <div>
          <div class="nm">${esc(s.step.replace(/_/g, ' '))}</div>
          <div class="de">${esc(s.detail || '')}</div>
          ${s.changed ? `<div class="sm">${esc(s.after)}</div>` : ''}
        </div>
      </div>`).join('');
    $('#prep-results').classList.remove('hidden');
  }

  async function standardize() {
    const smiles = $('#prep-smiles').value.trim();
    if (!smiles) { msg('err', 'Type or pick a SMILES string.'); return; }
    clearMsg();
    msg('info', 'Standardising…');
    try {
      const d = await api('/prep/standardize', { body: { smiles, steps: steps() }, timeout: 60000 });
      clearMsg();
      render(d);
    } catch (e) {
      await reportError(e);
      msg('err', e.message || 'Could not standardise that structure.');
    }
  }

  async function convert(fmt) {
    if (!current) return;
    const out = $('#prep-out');
    out.textContent = 'Converting…';
    try {
      const d = await api('/prep/convert', {
        body: { smiles: current.output, format: fmt }, timeout: 90000,
      });
      out.textContent = d.text;
      const ext = { smiles: 'smi', inchi: 'inchi', inchikey: 'txt',
        molblock: 'mol', pdb: 'pdb', xyz: 'xyz' }[fmt] || 'txt';
      const dl = $('#prep-dl');
      dl.href = 'data:text/plain;charset=utf-8,' + encodeURIComponent(d.text);
      dl.setAttribute('download', 'structure.' + ext);
      dl.hidden = false;
    } catch (e) {
      await reportError(e);
      out.textContent = e.message || 'Conversion failed.';
    }
  }

  $('#prep-go').addEventListener('click', standardize);
  $('#prep-smiles').addEventListener('keydown', (e) => { if (e.key === 'Enter') standardize(); });
  $$('[data-ex]').forEach((b) => b.addEventListener('click', () => {
    $('#prep-smiles').value = b.dataset.ex;
    standardize();
  }));
  $$('[data-fmt]').forEach((b) => b.addEventListener('click', () => {
    $$('[data-fmt]').forEach((o) => o.classList.remove('active'));
    b.classList.add('active');
    convert(b.dataset.fmt);
  }));

  $('#prep-copy').addEventListener('click', () => current && copy(current.output));
  $('#prep-copy-out').addEventListener('click', () => copy($('#prep-out').textContent));
  $('#prep-save').addEventListener('click', async () => {
    if (!current) return;
    try {
      await SB.saveItem('molecule', current.output, {
        smiles: current.output, source: 'prep', original: current.input,
        inchikey: current.inchikey, formula: current.formula,
      }, current.changed ? 'Standardised from ' + current.input : 'Standardised');
    } catch (e) { toast(e.message || 'Could not save', 'error'); }
  });
}());
