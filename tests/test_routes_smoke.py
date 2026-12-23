"""Every route answers something, and no view function shadows a module.

This exists because of a bug nothing else could see. `app.py` imports a module
called `dock_ticket` and then defined a view function with the same name:

    import dock_ticket
    ...
    @app.route('/dock/ticket')
    def dock_ticket():
        ticket = dock_ticket.issue(band)     # the function, not the module

At module scope the `def` rebinds the name, so the handler called `.issue()`
on itself and every request to that route was a 500. Nothing caught it. The
route audit only checks that a frontend call matches a handler's fields, the
unit tests do not start Flask, and the route is new, so no page had exercised
it yet. It shipped to production and was found by curling it.

Both checks here are cheap and would have caught it before the deploy.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ.setdefault('SKIP_MODEL_WARMUP', '1')


def _app():
    import app as app_module
    return app_module


class NoViewShadowsAModule(unittest.TestCase):
    """A `def` at module scope rebinds the name an import put there."""

    def test_no_view_function_is_named_after_an_imported_module(self):
        import types
        app_module = _app()
        modules = {name for name, value in vars(app_module).items()
                   if isinstance(value, types.ModuleType)}
        clashes = []
        for rule in app_module.app.url_map.iter_rules():
            endpoint = rule.endpoint
            if endpoint in modules:
                clashes.append('%s -> %s' % (rule.rule, endpoint))
        self.assertEqual(clashes, [], 'view functions shadowing imported '
                                      'modules: %s' % ', '.join(clashes))


class EveryPlainGetAnswers(unittest.TestCase):
    """No GET route that needs nothing should return a 500.

    Routes that take parameters, need a body, or need an account are skipped:
    a 401 or a 400 is a correct answer and this is not an authorisation test.
    What it catches is a handler that cannot run at all.
    """

    NEEDS_SETUP = {
        # Streams, or does real work that costs money or time.
        '/bert/chat', '/dock', '/dock/validate', '/notebook',
    }

    @classmethod
    def setUpClass(cls):
        cls.app = _app()
        cls.client = cls.app.app.test_client()

    def test_no_parameterless_get_route_raises(self):
        broken = []
        for rule in self.app.app.url_map.iter_rules():
            if 'GET' not in (rule.methods or ()):
                continue
            if rule.arguments:                       # needs a path parameter
                continue
            if rule.rule in self.NEEDS_SETUP or rule.rule.startswith('/static'):
                continue
            try:
                resp = self.client.get(rule.rule)
            except Exception as e:                   # noqa: BLE001
                broken.append('%s raised %s' % (rule.rule, e))
                continue
            if resp.status_code >= 500:
                broken.append('%s -> %d' % (rule.rule, resp.status_code))
        self.assertEqual(broken, [], 'routes that cannot answer: %s'
                                     % ', '.join(broken))


if __name__ == '__main__':
    unittest.main(verbosity=2)
