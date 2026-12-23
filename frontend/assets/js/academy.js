/* Academy index: courses, progress and certificates. */
(function () {
  const { api, esc, $, $$, icon, reportError, TIERS } = SB;

  // The cheapest paid tier, named from the registry rather than written in
  // here, so renaming a plan cannot leave the Academy advertising the old one.
  const UNLOCK_TIER = (Object.values(TIERS || {})
    .filter((t) => t.price_monthly > 0)
    .sort((a, b) => a.price_monthly - b.price_monthly)[0] || {}).name || 'a paid plan';

  function courseCard(c, prog) {
    const p = prog || { percent: 0, completed: 0, total: c.units, next: null, units: {} };
    const started = p.completed > 0;
    const next = p.next || (c.unit_list[0] && c.unit_list[0].slug);

    const units = c.unit_list.map((u, i) => {
      const done = (p.units || {})[u.slug] && p.units[u.slug].completed;
      return `<li>
        <span class="${done ? 'tick' : 'num'}">${done ? '✓' : i + 1}</span>
        ${u.locked
          // The label used to read just "plan", which told nobody anything:
          // not that the unit was locked, not what would unlock it, and the
          // reading time vanished too. It now names the tier, from TIERS
          // rather than from a word typed in here, and keeps the minutes so
          // a locked unit still shows what you would be getting.
          ? `<span class="muted">${esc(u.title)}</span>
             <span class="muted" style="font-size:.74rem">${u.minutes} min</span>
             <span class="lock" title="Free accounts get the first unit of every course">
               ${icon('lock')} ${esc(UNLOCK_TIER)}</span>`
          : `<a href="academy-unit?course=${esc(c.slug)}&unit=${esc(u.slug)}">${esc(u.title)}</a>
             <span class="muted" style="font-size:.74rem">${u.minutes} min</span>`}
      </li>`;
    }).join('');

    return `<div class="ac-card">
      <div>
        <span class="badge cyan">${esc(c.level)}</span>
        <h3 style="margin-top:9px">${esc(c.title)}</h3>
      </div>
      <p class="lede">${esc(c.summary)}</p>
      <div class="ac-meta">
        <span>${c.units} units</span><span>${c.minutes} min</span><span>${c.questions} questions</span>
      </div>
      ${started ? `<div><div class="bar"><i style="width:${p.percent}%"></i></div>
        <div class="muted" style="font-size:.76rem;margin-top:6px">${p.completed} of ${p.total} units</div></div>` : ''}
      <ul class="ac-units">${units}</ul>
      <div class="row" style="gap:8px;margin-top:auto;padding-top:6px;flex-wrap:wrap">
        <a class="btn btn-sm btn-primary" href="academy-unit?course=${esc(c.slug)}&unit=${esc(next)}">
          ${started ? (p.finished ? 'Review' : 'Continue') : 'Start'}</a>
        ${p.finished ? `<a class="btn btn-sm" href="academy-mastery?course=${esc(c.slug)}">Take the mastery test</a>` : ''}
      </div>
    </div>`;
  }

  // The guides come from the same registry the nav reads, so the Academy
  // cannot drift out of step with what the rest of the site says exists.
  // They sit under the courses rather than among them: a guide has no quiz,
  // no progress and no certificate, and presenting the two alike would
  // promise something the guides do not do.
  function renderGuides() {
    const host = document.getElementById('ac-guide-list');
    const section = document.getElementById('ac-guides');
    if (!host) return;
    const guides = SB.LEARN || [];
    if (!guides.length) {
      if (section) section.hidden = true;
      return;
    }
    host.innerHTML = guides.map((g) => `
      <article class="ac-card">
        <div style="display:flex;gap:11px;align-items:flex-start;margin-bottom:12px">
          <span class="mi-icon">${icon(g.icon)}</span>
          <div>
            <h3 style="margin:0;font-size:.95rem">${esc(g.title)}</h3>
            <p class="muted" style="font-size:.8rem;margin:5px 0 0;line-height:1.5">${esc(g.desc)}</p>
          </div>
        </div>
        <a class="btn btn-sm" href="${esc(g.href)}">Read the guide</a>
      </article>`).join('');
  }

  async function load() {
    renderGuides();
    try {
      const d = await api('/academy');
      const prog = d.progress || {};
      $('#ac-courses').innerHTML = d.courses.map((c) => courseCard(c, prog[c.slug])).join('');

      if (d.unlocked) $('#ac-gate').classList.add('hidden');

      const certs = d.certificates || [];
      if (certs.length) {
        $('#ac-cert-list').innerHTML = certs.map((c) => {
          const course = d.courses.find((x) => x.slug === c.course);
          return `<div class="cert-row">
            <span style="width:20px;color:var(--cyan)">${icon('star')}</span>
            <div style="flex:1">
              <div style="font-weight:600;font-size:.9rem">${esc(course ? course.title : c.course)}</div>
              <div class="code">${esc(c.code)}</div>
            </div>
            <a class="btn btn-sm" href="certificate?code=${encodeURIComponent(c.code)}">View</a>
          </div>`;
        }).join('');
        $('#ac-certs').classList.remove('hidden');
      }
    } catch (e) {
      await reportError(e);
      $('#ac-courses').innerHTML =
        '<p class="muted" style="font-size:.88rem">Could not load the courses. Reload the page.</p>';
    }
  }

  load();
}());
