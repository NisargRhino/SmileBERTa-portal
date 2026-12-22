/* The admin metrics dashboard. Nulls render as "no data yet", never as zero. */
(function () {
  const { api, esc, $, reportError } = SB;

  // A value that cannot be computed is not the same as a value of zero, and
  // conflating them is how a pitch deck ends up claiming 0% churn on a
  // product with no subscriptions.
  function val(v, suffix) {
    if (v === null || v === undefined) {
      return '<div class="v none">no data yet</div>';
    }
    return `<div class="v">${esc(String(v))}${suffix ? esc(suffix) : ''}</div>`;
  }

  function kpi(label, value, sub, def) {
    return `<div class="kpi">
      <div class="k">${esc(label)}${def ? `<span class="hint" title="${esc(def)}">?</span>` : ''}</div>
      ${value}
      ${sub ? `<div class="s">${esc(sub)}</div>` : ''}
    </div>`;
  }

  function money(n) {
    if (n === null || n === undefined) return null;
    return '$' + Number(n).toFixed(2);
  }

  function render(d) {
    const D = d.definitions || {};
    const ue = d.unit_economics || {};
    const weeks = d.signups_per_week || [];
    const recent = weeks.slice(-4).reduce((a, w) => a + w.signups, 0);

    $('#m-kpis').innerHTML = [
      kpi('Signups, last 4 weeks', val(recent), `${weeks.length} weeks tracked`, D.signups),
      kpi('Activation', val(d.activation.percent, '%'),
          `${d.activation.activated} of ${d.activation.users} accounts`, D.activation),
      kpi('Weekly active', val(d.weekly_active), 'ran a tool in 7 days', D.weekly_active),
      kpi('Free to paid', val(d.conversion.percent, '%'),
          `${d.conversion.paid} of ${d.conversion.users}`, D.conversion),
      kpi('MRR', val(money(d.mrr.total)), 'yearly counted monthly', D.mrr),
      kpi('Churn, 30 days', val(d.churn.percent, '%'),
          `${d.churn.lost} of ${d.churn.base}`, D.churn),
      kpi('Bert spend, 30 days', val(money(d.bert_spend.usd)),
          `${d.bert_spend.messages} messages`, D.cost_per_user),
      kpi('Cost per active user', val(money(ue.cost_per_active_user)),
          'Bert spend only', D.cost_per_user),
      kpi('Gross margin', val(ue.gross_margin_percent, '%'),
          'MRR minus Bert spend', D.gross_margin),
      kpi('Breakeven', val(d.breakeven), 'Researcher subs to cover fixed cost'),
    ].join('');

    const max = Math.max(1, ...weeks.map((w) => w.signups));
    $('#m-spark').innerHTML = weeks.map((w) =>
      `<i style="height:${Math.round(100 * w.signups / max)}%" title="${esc(w.week)}: ${w.signups}"></i>`).join('');
    $('#m-signup-total').textContent = weeks.reduce((a, w) => a + w.signups, 0) + ' total';
    if (weeks.length) {
      $('#m-spark-range').textContent = `${weeks[0].week} to ${weeks[weeks.length - 1].week}`;
    }

    const topCount = Math.max(1, ...(d.funnel || []).map((s) => s.count));
    $('#m-funnel').innerHTML = (d.funnel || []).map((s) => `
      <div class="funnel-row">
        <span>${esc(s.step)}</span>
        <span class="track"><i style="width:${Math.round(100 * s.count / topCount)}%"></i></span>
        <span class="n">${s.count}${s.of_previous === null ? '' : ` · ${s.of_previous}%`}</span>
      </div>`).join('');

    const plans = Object.entries(d.mrr.by_plan || {});
    $('#m-revenue').innerHTML = plans.length ? `<table class="m">
      <thead><tr><th>Plan</th><th class="num">Subscriptions</th><th class="num">Price</th><th class="num">MRR</th></tr></thead>
      <tbody>${plans.map(([name, p]) => `<tr>
        <td>${esc(name)}</td><td class="num">${p.subscriptions}</td>
        <td class="num">$${p.price_monthly.toFixed(2)}</td>
        <td class="num">$${p.mrr.toFixed(2)}</td></tr>`).join('')}
      </tbody></table>
      <p class="muted" style="font-size:.76rem;margin:11px 0 0">${esc(d.mrr.note)}</p>`
      : '<p class="muted" style="font-size:.86rem;margin:0">No paid subscriptions yet.</p>';

    $('#m-defs').innerHTML = Object.entries(D)
      .map(([k, v]) => `<dt>${esc(k.replace(/_/g, ' '))}</dt><dd>${esc(v)}</dd>`).join('');
    $('#m-generated').textContent = 'Generated ' + d.generated_at + ' UTC. '
      + (ue.note || '');
  }

  async function load() {
    if (!SB.auth.loggedIn() || !SB.auth.isAdmin()) {
      $('#m-denied').classList.remove('hidden');
      return;
    }
    try {
      const d = await api('/admin/metrics');
      $('#m-main').classList.remove('hidden');
      render(d);
    } catch (e) {
      await reportError(e);
      $('#m-denied').classList.remove('hidden');
    }
  }

  load();
}());
