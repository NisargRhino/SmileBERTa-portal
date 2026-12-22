/* The lab inquiry form. Same endpoint the About page uses. */
(function () {
  const { api, esc, $, reportError } = SB;

  function msg(kind, text) {
    const el = $('#lf-msg');
    el.className = kind === 'err' ? 'notice err' : 'notice ok';
    el.textContent = text;
    el.classList.remove('hidden');
  }

  $('#lab-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const name = $('#lf-name').value.trim();
    const email = $('#lf-email').value.trim();
    if (!name || !email) { msg('err', 'Name and email are required.'); return; }

    const btn = $('#lf-send');
    btn.disabled = true;
    btn.textContent = 'Sending…';
    try {
      // The field names are the ones the handler reads: institution and
      // group_size, not org and size.
      await api('/lab-inquiry', {
        body: {
          name,
          email,
          institution: $('#lf-org').value.trim(),
          group_size: $('#lf-size').value,
          message: $('#lf-note').value.trim(),
        },
      });
      $('#lab-form').reset();
      msg('ok', 'Thanks. We will reply within a day.');
    } catch (err) {
      await reportError(err);
      msg('err', err.message || 'Could not send that. Email nisarg@smileberta.com instead.');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Send';
    }
  });
}());
