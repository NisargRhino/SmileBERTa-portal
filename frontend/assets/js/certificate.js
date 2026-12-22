/* Public certificate verification. No account needed: that is the point. */
(function () {
  const { api, esc, $, icon, toast } = SB;

  function fmtDate(ts) {
    if (!ts) return 'today';
    const d = new Date(String(ts).replace(' ', 'T')
      + (/[Zz]|[+-]\d\d:?\d\d$/.test(ts) ? '' : 'Z'));
    return isNaN(d) ? esc(ts) : d.toLocaleDateString(undefined,
      { year: 'numeric', month: 'long', day: 'numeric' });
  }

  function show(c) {
    $('#cert-loading').classList.add('hidden');
    $('#cert-mark').innerHTML = icon('star');
    $('#cert-course').textContent = c.course;
    $('#cert-holder').textContent = c.holder;
    $('#cert-line').textContent = c.units
      ? `for completing all ${c.units} units and passing the mastery test`
      : 'for passing the mastery test';
    $('#cert-date').textContent = fmtDate(c.issued_at);
    $('#cert-score').textContent = c.score + '%';
    $('#cert-code').textContent = c.code;
    document.title = `${c.course} – ${c.holder} | SmileBERTa Academy`;
    $('#cert-found').classList.remove('hidden');
  }

  function notFound() {
    $('#cert-loading').classList.add('hidden');
    $('#cert-missing').classList.remove('hidden');
  }

  async function verify(code) {
    if (!code) { notFound(); return; }
    try {
      show(await api('/certificate/' + encodeURIComponent(code)));
    } catch (e) {
      notFound();
    }
  }

  $('#cert-go').addEventListener('click', () => {
    const v = $('#cert-input').value.trim();
    if (!v) return;
    const u = new URL(location.href);
    u.searchParams.set('code', v);
    location.href = u.toString();
  });
  $('#cert-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') $('#cert-go').click();
  });
  $('#cert-copy').addEventListener('click', () => {
    SB.copy(location.href);
    toast('Link copied');
  });

  verify(SB.param('code'));
}());
