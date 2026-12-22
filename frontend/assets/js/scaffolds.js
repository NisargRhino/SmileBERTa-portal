/* Bemis-Murcko scaffold decomposition and R-group tables. */
(function () {
  const { api, esc, $, $$, toast } = SB;

  function msg(el, kind, text) {
    const node = $(el);
    node.className = kind === 'err' ? 'notice err' : 'notice info';
    node.textContent = text;
    node.classList.remove('hidden');
  }
  function clear(el) { $(el).classList.add('hidden'); }

  function stat(k, v) {
    return `<div class="sc-stat"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  }

  async function drawAll(rows) {
    for (let i = 0; i < rows.length; i += 1) {
      const el = document.getElementById('sc-pic-' + i);
      if (!el) continue;
      try {
        el.innerHTML = await SB.depictSVG(rows[i].scaffold, { width: 180, height: 130 });
      } catch (e) {
        el.innerHTML = '<span class="muted" style="font-size:.7rem">no preview</span>';
      }
    }
  }

  function render(d) {
    $('#sc-out').classList.remove('hidden');
    $('#sc-stats').innerHTML = [
      stat('Molecules', d.molecules),
      stat('Scaffolds', d.distinct_scaffolds),
      stat('Generic forms', d.distinct_generic),
      stat('Appear once', d.singletons),
      stat('No ring system', d.acyclic),
    ].join('');

    const notes = [];
    if (d.acyclic) {
      notes.push(`${d.acyclic} molecule${d.acyclic === 1 ? ' has' : 's have'} no ring ` +
                 'system and so no Murcko scaffold');
    }
    if (d.unparsed_n) notes.push(`${d.unparsed_n} could not be parsed`);
    $('#sc-note').textContent = notes.join(' · ');

    $('#sc-cards').innerHTML = d.scaffolds.map((s, i) => `
      <div class="sc-card" data-core="${esc(s.scaffold)}" style="cursor:pointer"
           title="Use as the R-group core">
        <div class="pic" id="sc-pic-${i}"></div>
        <div class="meta">
          <div class="n">${s.count}<span class="muted"
            style="font-size:.72rem;font-weight:400"> molecule${s.count === 1 ? '' : 's'}</span></div>
          <div class="smi">${esc(s.scaffold)}</div>
        </div>
      </div>`).join('');

    $$('#sc-cards .sc-card').forEach((card) => {
      card.addEventListener('click', () => {
        $('#sc-core').value = card.dataset.core;
        $('#sc-core').scrollIntoView({ behavior: 'smooth', block: 'center' });
      });
    });

    $('#sc-method').textContent = `${d.method} ${d.note}`;
    if (d.unparsed_n) {
      $('#sc-method').textContent +=
        ` Not parsed: ${d.unparsed.join(', ')}${d.unparsed_n > d.unparsed.length ? ' …' : ''}`;
    }
    drawAll(d.scaffolds);
  }

  async function run() {
    const text = $('#sc-input').value.trim();
    if (!text) { toast('Paste some molecules first', 'error'); return; }
    const btn = $('#sc-run');
    btn.disabled = true;
    msg('#sc-msg', 'info', 'Decomposing…');
    try {
      const d = await api('/scaffolds', { body: { smiles: text, top: 60 } });
      clear('#sc-msg');
      render(d);
    } catch (e) {
      msg('#sc-msg', 'err', e.message || 'Could not decompose that set.');
      $('#sc-out').classList.add('hidden');
    } finally {
      btn.disabled = false;
    }
  }

  async function rgroups() {
    const core = $('#sc-core').value.trim();
    if (!core) { toast('Give a core, or click a scaffold above', 'error'); return; }
    const btn = $('#sc-rg');
    btn.disabled = true;
    msg('#sc-rg-msg', 'info', 'Decomposing against the core…');
    try {
      const d = await api('/scaffolds/rgroups', {
        body: { smiles: $('#sc-input').value.trim(), core },
      });
      clear('#sc-rg-msg');
      const cols = d.labels;
      $('#sc-rg-out').innerHTML = `
        <table class="rg">
          <thead><tr><th>Molecule</th>${cols.map((c) => `<th>${esc(c)}</th>`).join('')}</tr></thead>
          <tbody>${d.rows.map((r) => `
            <tr><td>${esc(r.molecule)}</td>${
              cols.map((c) => `<td>${esc(r.groups[c] || '–')}</td>`).join('')}</tr>`).join('')}
          </tbody>
        </table>
        <p class="muted" style="font-size:.74rem;margin-top:10px">
          ${d.matched} matched the core${d.unmatched ? `, ${d.unmatched} did not` : ''}. ${esc(d.method)}
        </p>`;
    } catch (e) {
      msg('#sc-rg-msg', 'err', e.message || 'Could not decompose against that core.');
      $('#sc-rg-out').innerHTML = '';
    } finally {
      btn.disabled = false;
    }
  }

  $('#sc-run').addEventListener('click', run);
  $('#sc-rg').addEventListener('click', rgroups);
})();
