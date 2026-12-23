/* Shared plumbing for the single-input tool pages.
 *
 * A batch of tools landed at once and they all have the same shape: a short
 * form, one POST, and a rendered answer. Written out longhand that is one
 * copy per tool of the same loading state, the same error handling, the same
 * metering-limit branch and the same empty state -- and one place per tool
 * for them to drift apart, which is how the nav once came to advertise a
 * different number of tools than it actually offered.
 *
 * So the plumbing lives here once and each page supplies only the two things
 * that are genuinely its own: the fields it collects and how it draws the
 * result. Nothing here knows about any particular tool.
 *
 * Depends on core.js for SB.api, SB.esc and SB.limitReached.
 */
(function () {
  const { api, esc, limitReached } = window.SB;

  /* ── small renderers, shared by the result views ─────────────────────── */

  /** A row of labelled figures. `null` renders as "not reported", never 0. */
  function stats(pairs) {
    const cells = pairs
      .filter((p) => p)
      .map(([k, v, sub]) => `<div class="tk-stat"><div class="k">${esc(k)}</div>
        <div class="v${v === null || v === undefined ? ' none' : ''}">${
          v === null || v === undefined ? 'not reported' : esc(String(v))}</div>
        ${sub ? `<div class="s">${esc(sub)}</div>` : ''}</div>`)
      .join('');
    return `<div class="tk-stats">${cells}</div>`;
  }

  /** A table from column definitions and rows. */
  function table(cols, rows, opts) {
    if (!rows || !rows.length) return '';
    const o = opts || {};
    const head = cols.map((c) => `<th${c.mono ? ' class="mono"' : ''}>${esc(c.label)}</th>`).join('');
    const body = rows.map((row) => {
      const cells = cols.map((c) => {
        const raw = typeof c.get === 'function' ? c.get(row) : row[c.key];
        const text = raw === null || raw === undefined || raw === ''
          ? '<span class="muted">no value</span>'
          : (c.html ? raw : esc(String(raw)));
        return `<td${c.mono ? ' class="mono"' : ''}>${text}</td>`;
      }).join('');
      return `<tr>${cells}</tr>`;
    }).join('');
    return `<div class="tk-scroll"><table class="tk-table">
      <thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>
      ${o.note ? `<p class="tk-note">${esc(o.note)}</p>` : ''}`;
  }

  /** The "how this number was arrived at" line every tool result carries. */
  function basis(data) {
    const parts = [];
    if (data.method) parts.push(data.method);
    if (data.source) parts.push('Source: ' + data.source);
    if (data.citation) parts.push(data.citation);
    let html = '';
    if (parts.length) html += `<p class="tk-method">${esc(parts.join(' · '))}</p>`;
    if (data.basis) html += `<p class="tk-basis">${esc(data.basis)}</p>`;
    return html;
  }

  function pill(text, tone) {
    return `<span class="tk-pill${tone ? ' ' + tone : ''}">${esc(String(text))}</span>`;
  }

  function link(href, text) {
    if (!href) return esc(text || '');
    return `<a href="${esc(href)}" target="_blank" rel="noopener">${esc(text || href)}</a>`;
  }

  /* ── the page runtime ────────────────────────────────────────────────── */

  /**
   * Wire up a tool page.
   *
   * spec.endpoint  POST path on the API
   * spec.fields    [{id, label, type, placeholder, value, rows, hint, options}]
   * spec.submit    button label
   * spec.payload   (values) => body object
   * spec.render    (data, values) => HTML string
   * spec.empty     (data) => string|null, shown instead of render when the
   *                answer is legitimately "nothing found"
   * spec.onReady   optional, called once after the form is built
   */
  function toolPage(spec) {
    const root = document.getElementById('tool-root');
    if (!root) return;

    const fields = spec.fields || [];
    root.innerHTML = `
      <div class="panel tk-form">
        <div class="panel-body">
          ${fields.map(fieldHtml).join('')}
          <div class="row" style="margin-top:13px">
            <button id="tk-run" class="btn btn-primary">${esc(spec.submit || 'Run')}</button>
            ${spec.secondary ? `<button id="tk-second" class="btn">${esc(spec.secondary.label)}</button>` : ''}
          </div>
        </div>
      </div>
      <div id="tk-msg" class="hidden"></div>
      <div id="tk-out" class="hidden"></div>`;

    const btn = document.getElementById('tk-run');
    const msg = document.getElementById('tk-msg');
    const out = document.getElementById('tk-out');

    function values() {
      const v = {};
      fields.forEach((f) => {
        const el = document.getElementById('tk-' + f.id);
        if (!el) return;
        v[f.id] = f.type === 'checkbox' ? el.checked : el.value.trim();
      });
      return v;
    }

    // Tones match the classes the rest of the site already uses: `info`,
    // `warn`, `err`.
    function say(text, tone) {
      msg.className = 'notice ' + (tone || 'info');
      msg.innerHTML = text;
      msg.classList.remove('hidden');
    }

    async function run() {
      const v = values();
      const required = fields.filter((f) => f.required !== false && f.type !== 'checkbox');
      const missing = required.find((f) => !v[f.id]);
      if (missing) {
        say('Fill in <strong>' + esc(missing.label) + '</strong> first.', 'warn');
        out.classList.add('hidden');
        return;
      }
      msg.classList.add('hidden');
      out.classList.add('hidden');
      btn.disabled = true;
      const original = btn.textContent;
      btn.textContent = 'Working…';
      try {
        const data = await api(spec.endpoint, {
          body: spec.payload ? spec.payload(v) : v,
        });
        const nothing = spec.empty ? spec.empty(data) : null;
        if (nothing) {
          say(esc(nothing), 'warn');
          // A tool that found nothing still says how it looked.
          out.innerHTML = basis(data);
          out.classList.remove('hidden');
          return;
        }
        out.innerHTML = spec.render(data, v);
        out.classList.remove('hidden');
        if (spec.afterRender) spec.afterRender(data, out);
      } catch (err) {
        // A metering refusal is not a failure and must not read like one.
        // core.js signals it as HTTP 429 carrying `err.limit`, and
        // limitReached takes that payload rather than the error itself --
        // which is what the first version of this passed, so the dialog would
        // have had no limit, no reset date and no upgrade link in it.
        // reportError is deliberately not called as well: it raises a toast,
        // which would duplicate the message already shown inline.
        if (err && err.limit) { limitReached(err.limit); return; }
        say(esc((err && err.message) || 'That did not work.'), 'err');
      } finally {
        btn.disabled = false;
        btn.textContent = original;
      }
    }

    btn.addEventListener('click', run);
    // Enter submits from any single-line input, which is what anyone typing a
    // drug name into a one-box form expects.
    fields.forEach((f) => {
      if (f.type === 'textarea' || f.type === 'checkbox') return;
      const el = document.getElementById('tk-' + f.id);
      el && el.addEventListener('keydown', (e) => { if (e.key === 'Enter') run(); });
    });
    if (spec.secondary) {
      document.getElementById('tk-second')
        .addEventListener('click', () => spec.secondary.onClick(values(), { say, out, basis }));
    }
    if (spec.onReady) spec.onReady({ say, out, run, values });
    return { run, say, values };
  }

  function fieldHtml(f) {
    const id = 'tk-' + f.id;
    const hint = f.hint ? `<p class="tk-hint">${esc(f.hint)}</p>` : '';
    if (f.type === 'textarea') {
      return `<label class="label" for="${id}">${esc(f.label)}</label>
        <textarea id="${id}" class="input" rows="${f.rows || 6}" spellcheck="false"
          style="font-family:var(--mono);font-size:.8rem"
          placeholder="${esc(f.placeholder || '')}">${esc(f.value || '')}</textarea>${hint}`;
    }
    if (f.type === 'select') {
      const opts = (f.options || []).map((o) =>
        `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join('');
      return `<label class="label" for="${id}">${esc(f.label)}</label>
        <select id="${id}" class="input">${opts}</select>${hint}`;
    }
    if (f.type === 'checkbox') {
      return `<label class="tk-check"><input type="checkbox" id="${id}"${f.value ? ' checked' : ''}>
        <span>${esc(f.label)}</span></label>${hint}`;
    }
    return `<label class="label" for="${id}">${esc(f.label)}</label>
      <input id="${id}" class="input" type="text" spellcheck="false"
        value="${esc(f.value || '')}" placeholder="${esc(f.placeholder || '')}"
        ${f.mono === false ? '' : 'style="font-family:var(--mono);font-size:.82rem"'}>${hint}`;
  }

  window.SB.tk = { toolPage, stats, table, basis, pill, link };
})();
