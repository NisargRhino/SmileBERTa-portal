/* Matched molecular pairs: single-change analogues and what the change moved. */
(function () {
  const { api, esc, $, toast } = SB;

  // Which direction is "worse" depends on the property, so the arrow only
  // reports the sign. Calling a logP rise bad would be a judgement the tool
  // has no basis for.
  const LABELS = {
    mw: 'MW', logp: 'logP', tpsa: 'TPSA', hbd: 'HBD', hba: 'HBA',
    rotatable: 'Rot. bonds', heavy_atoms: 'Heavy atoms',
  };
  const DECIMALS = { mw: 1, logp: 2, tpsa: 1 };

  function delta(key, value) {
    const places = DECIMALS[key] ?? 0;
    const cls = value > 0 ? 'up' : (value < 0 ? 'down' : 'flat');
    const sign = value > 0 ? '+' : '';
    return `<div class="d"><span class="k">${LABELS[key] || key}</span>` +
           `<span class="v ${cls}">${sign}${value.toFixed(places)}</span></div>`;
  }

  function status(html) {
    $('#mp-status').innerHTML = html;
  }

  async function draw(smiles, el) {
    try {
      const svg = await SB.depictSVG(smiles, { width: 140, height: 105 });
      if (svg) el.innerHTML = svg;
    } catch (e) {
      // A depiction failure must not hide the row's numbers, which are the
      // point of the tool.
      el.innerHTML = '<span class="muted" style="font-size:.7rem">no depiction</span>';
    }
  }

  async function run() {
    const smiles = $('#mp-smiles').value.trim();
    if (!smiles) { toast('Enter a molecule first', 'error'); return; }
    const btn = $('#mp-run');
    btn.disabled = true;
    status('<div class="notice">Fragmenting neighbours…</div>');
    $('#mp-out').classList.add('hidden');
    try {
      const d = await api('/matched-pairs', {
        body: { smiles, max_cuts: Number($('#mp-cuts').value), top: 30 },
      });
      status('');
      $('#mp-out').classList.remove('hidden');

      $('#mp-query-smiles').textContent = d.query;
      const qp = d.query_properties;
      $('#mp-query-props').textContent =
        `MW ${qp.mw} · logP ${qp.logp} · TPSA ${qp.tpsa} · ${qp.heavy_atoms} heavy atoms`;
      draw(d.query, $('#mp-query-struct'));

      $('#mp-count').textContent = d.found
        ? `${d.pairs.length} shown of ${d.found} found, from ${d.fragmented} neighbours fragmented`
        : 'none found';
      $('#mp-method').textContent = `${d.method} ${d.recall_note} ${d.basis}`;

      if (!d.found) {
        $('#mp-pairs').innerHTML =
          '<div class="mp-row"><div></div><div class="muted">No analogue in the reference ' +
          'set differs from this molecule by a single substituent. A set of ~8,000 ' +
          'compounds is small, so this is common for anything unusual.</div><div></div></div>';
        return;
      }

      $('#mp-pairs').innerHTML = d.pairs.map((p, i) => `
        <div class="mp-row">
          <div class="struct" id="mp-s${i}"></div>
          <div>
            <div class="mp-smiles">${esc(p.smiles)}</div>
            <div class="mp-tf">${esc(p.from)} <b>&rarr;</b> ${esc(p.to)}</div>
            <div class="mp-tag">
              core ${p.core_atoms} heavy atoms · Tanimoto ${p.similarity}${
                p.name ? ` · ${esc(p.name)}` : ''}
            </div>
          </div>
          <div class="mp-deltas">
            ${Object.keys(LABELS).map((k) => delta(k, p.delta[k])).join('')}
          </div>
        </div>`).join('');

      d.pairs.forEach((p, i) => draw(p.smiles, $(`#mp-s${i}`)));
    } catch (e) {
      status(`<div class="notice err">${esc(e.message || 'Could not find analogues.')}</div>`);
    } finally {
      btn.disabled = false;
    }
  }

  $('#mp-run').addEventListener('click', run);
  $('#mp-smiles').addEventListener('keydown', (e) => { if (e.key === 'Enter') run(); });

  const pre = SB.param('smiles');
  if (pre) { $('#mp-smiles').value = pre; run(); }
})();
