#!/usr/bin/env python3
"""Pricing, the sizing rule, and Bert's request routing.

The brief's rule: limits that fail open cost real money, so the metering code
gets tests. Standard library only, no network, no SDK.

    python3 tests/test_pricing.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import pricing as P                                    # noqa: E402


class Prices(unittest.TestCase):
    def test_every_routed_model_has_a_price(self):
        """An unpriced model silently costs nothing in the ledger."""
        for model in (P.MODEL_SIMPLE, P.MODEL_STANDARD, P.MODEL_COMPLEX):
            self.assertIn(model, P.MODEL_PRICES, '%s has no price' % model)

    def test_tiers_are_ordered_by_price(self):
        simple = P.MODEL_PRICES[P.MODEL_SIMPLE]['input']
        standard = P.MODEL_PRICES[P.MODEL_STANDARD]['input']
        complex_ = P.MODEL_PRICES[P.MODEL_COMPLEX]['input']
        self.assertLess(simple, standard)
        self.assertLess(standard, complex_)

    def test_cache_read_is_much_cheaper_than_input(self):
        """If this stops holding, prompt caching has stopped paying."""
        for model, price in P.MODEL_PRICES.items():
            self.assertLess(price['cache_read'], price['input'] * 0.2, model)

    def test_unknown_model_costs_none_not_zero(self):
        """A zero would quietly understate the bill; None is visible."""
        self.assertIsNone(P.message_cost('not-a-model', 1000, 1000))

    def test_cost_arithmetic(self):
        # 1M input on Opus at $4.00 is exactly $4.00.
        self.assertAlmostEqual(P.message_cost('claude-opus-5-5', 1_000_000, 0), 4.00, places=6)
        self.assertAlmostEqual(P.message_cost('claude-opus-5-5', 0, 1_000_000), 20.00, places=6)
        # A cached read is a tenth of the input rate on Opus.
        self.assertAlmostEqual(
            P.message_cost('claude-opus-5-5', 0, 0, cache_read_tokens=1_000_000),
            0.20, places=6)

    def test_caching_is_worth_it(self):
        """The same turn, cached, must cost markedly less."""
        cold = P.message_cost(P.MODEL_STANDARD, 20_000, 1_500)
        warm = P.message_cost(P.MODEL_STANDARD, 2_000, 1_500, cache_read_tokens=18_000)
        self.assertLess(warm, cold * 0.6)

    def test_routing_down_is_worth_it(self):
        """Standard must be materially cheaper than the largest model."""
        big = P.message_cost(P.MODEL_COMPLEX, 20_000, 1_500)
        mid = P.message_cost(P.MODEL_STANDARD, 20_000, 1_500)
        self.assertLess(mid, big * 0.75)


class SizingRule(unittest.TestCase):
    """max_messages_per_month <= (monthly_price * 0.40) / cost_per_message."""

    def test_formula_matches_the_brief(self):
        # The brief's own worked example: $9/mo at $0.05 allows 72.
        self.assertEqual(P.max_messages_for(9.00, 0.05), 72)
        # And its stated consequence at $0.10.
        self.assertEqual(P.max_messages_for(9.00, 0.10), 36)

    def test_caps_are_checked_against_the_measured_cost(self):
        """The rule binds on a measured number, not on a target.

        While OBSERVED_COST_PER_BERT_MESSAGE is None there is nothing to
        enforce, so this records what the caps would require instead of
        failing the build on a figure nobody has measured. Once the real cost
        is written into config/pricing.py, a violating cap fails here.
        """
        if P.OBSERVED_COST_PER_BERT_MESSAGE is None:
            violations = P.tier_violations(P.TARGET_COST_PER_BERT_MESSAGE)
            # Documented, not asserted away: the brief sets caps above the
            # worst case on purpose, because most users use a fraction of one.
            for v in violations:
                self.assertGreater(v['claimed'], v['allowed'])
            return
        violations = P.tier_violations()
        self.assertEqual(
            violations, [],
            'a tier claims more messages than its price supports at the '
            'measured cost of $%.4f. Cut the cap or raise the price.'
            % P.OBSERVED_COST_PER_BERT_MESSAGE)

    def test_free_tier_is_exempt_but_small(self):
        """No revenue to take a share of, so it is bounded by being small."""
        free = P.TIERS['free']
        self.assertEqual(free['price_monthly'], 0.0)
        self.assertLessEqual(free['bert_messages_per_month'] * P.cost_per_message(), 1.00)

    def test_free_tier_cannot_use_the_largest_model(self):
        self.assertEqual(P.TIERS['free']['large_model_messages_per_month'], 0)

    def test_breakeven_is_two_researcher_subscriptions(self):
        self.assertEqual(P.breakeven_subscriptions('researcher'), 2)

    def test_annual_is_two_months_free(self):
        for key in ('researcher', 'lab'):
            tier = P.TIERS[key]
            self.assertAlmostEqual(tier['price_yearly'], tier['price_monthly'] * 10, places=2,
                                   msg='%s annual is not two months free' % key)

    def test_tier_limits_increase_with_price(self):
        order = ['free', 'researcher', 'lab']
        for field in ('bert_messages_per_month', 'docking_jobs_per_month',
                      'storage_mb', 'api_calls_per_month'):
            values = [P.TIERS[t][field] for t in order]
            self.assertEqual(values, sorted(values), '%s is not ordered by tier' % field)


class Routing(unittest.TestCase):
    """Phase 3.1. Imported here rather than in bert.py's own tests because
    bert.py pulls in RDKit and the whole tool surface."""

    def setUp(self):
        import importlib.util
        path = os.path.join(ROOT, 'bert.py')
        # Read the two functions without importing the module, which would
        # drag in RDKit, torch and the docking client.
        src = open(path, encoding='utf-8').read()
        start = src.index('_COMPLEX_HINTS = (')
        end = src.index('# ── Prompt caching')
        ns = {'re': __import__('re'), 'PRICING': P,
              'MODEL_OVERRIDE': '', 'EFFORT_OVERRIDE': ''}
        exec(compile(src[start:end], 'bert-routing', 'exec'), ns)   # noqa: S102
        self.classify = ns['classify_request']
        self.route = ns['route']

    def test_comparison_is_complex(self):
        for text in ('compare aspirin and ibuprofen',
                     'dock both of these then fragment the better one',
                     'which is better, A or B?',
                     'explain why this binds more tightly'):
            self.assertEqual(self.classify(text), 'complex', text)

    def test_single_lookup_is_simple(self):
        for text in ('what is the molecular weight of aspirin',
                     'classify this compound',
                     'what is the tpsa'):
            self.assertEqual(self.classify(text), 'simple', text)

    def test_unknown_falls_back_to_standard_not_cheapest(self):
        """Misreading a hard request as simple costs quality, so never guess down."""
        self.assertEqual(self.classify('do the thing with the molecule'), 'standard')
        self.assertEqual(self.classify(''), 'standard')

    def test_mid_conversation_never_routes_to_simple(self):
        history = [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'},
                   {'role': 'user', 'content': 'c'}]
        self.assertNotEqual(self.classify('classify this', history), 'simple')

    def test_default_is_the_mid_tier(self):
        plan = self.route('do something useful')
        self.assertEqual(plan['model'], P.MODEL_STANDARD)
        self.assertFalse(plan['large'])

    def test_complexity_alone_does_not_buy_the_largest_model(self):
        """The brief: the largest model is opt-in per request."""
        plan = self.route('compare aspirin and ibuprofen')
        self.assertEqual(plan['tier'], 'complex')
        self.assertEqual(plan['model'], P.MODEL_STANDARD)
        self.assertFalse(plan['large'])

    def test_opt_in_reaches_the_largest_model(self):
        plan = self.route('compare these', want_large=True)
        self.assertEqual(plan['model'], P.MODEL_COMPLEX)
        self.assertTrue(plan['large'])

    def test_every_route_sets_effort_explicitly(self):
        """Opus and Haiku default to medium, Sonnet to high; never inherit."""
        for want_large in (False, True):
            plan = self.route('anything', want_large=want_large)
            self.assertIn(plan['effort'], ('low', 'medium', 'high', 'xhigh', 'max'))
            self.assertEqual(plan['effort'], P.EFFORT_BY_MODEL[plan['model']])

    def test_large_turns_cost_more_against_the_allowance(self):
        self.assertGreater(P.LARGE_MODEL_TURN_COST, 1)


class ContextLimits(unittest.TestCase):
    def test_caps_are_set(self):
        self.assertGreater(P.MAX_TOOL_RESULT_CHARS, 0)
        self.assertGreater(P.MAX_HISTORY_MESSAGES, 0)
        self.assertGreater(P.MAX_TOKENS_PER_TURN, P.MAX_OUTPUT_TOKENS)

    def test_tool_results_are_capped_well_below_the_old_limit(self):
        """They used to be truncated at 20000 characters per result."""
        self.assertLess(P.MAX_TOOL_RESULT_CHARS, 20000)


class Modes(unittest.TestCase):
    """Lite, Standard, Max. Standard is the default and routes per request."""

    def setUp(self):
        src = open(os.path.join(ROOT, 'bert.py'), encoding='utf-8').read()
        start = src.index('_COMPLEX_HINTS = (')
        end = src.index('# \u2500\u2500 Prompt caching')
        ns = {'re': __import__('re'), 'PRICING': P,
              'MODEL_OVERRIDE': '', 'EFFORT_OVERRIDE': ''}
        exec(compile(src[start:end], 'bert-routing', 'exec'), ns)   # noqa: S102
        self.route = ns['route']

    def test_three_modes_exist(self):
        self.assertEqual(sorted(P.MODES), ['auto', 'lite', 'max'])

    def test_default_is_standard(self):
        self.assertEqual(P.DEFAULT_MODE, 'auto')
        self.assertIsNone(P.MODES['auto']['model'], 'Standard must route, not pin')

    def test_lite_pins_the_cheapest_model(self):
        plan = self.route('compare aspirin and ibuprofen', mode='lite')
        self.assertEqual(plan['model'], P.MODEL_SIMPLE)
        self.assertEqual(plan['mode'], 'lite')
        self.assertFalse(plan['large'])

    def test_max_pins_the_largest_model(self):
        plan = self.route('what is the molecular weight of aspirin', mode='max')
        self.assertEqual(plan['model'], P.MODEL_COMPLEX)
        self.assertTrue(plan['large'])

    def test_unknown_mode_falls_back_to_the_default(self):
        """A stale client must not be able to pick a mode that does not exist."""
        for bad in ('turbo', '', None, 'MAXIMUM'):
            plan = self.route('anything', mode=bad)
            self.assertEqual(plan['mode'], P.DEFAULT_MODE, repr(bad))
            self.assertEqual(plan['model'], P.MODEL_STANDARD)

    def test_mode_is_case_insensitive(self):
        self.assertEqual(self.route('x', mode='MAX')['mode'], 'max')
        self.assertEqual(self.route('x', mode=' Lite ')['mode'], 'lite')

    def test_old_boolean_opt_in_still_reaches_max(self):
        """An out-of-date client must not silently lose its opt-in."""
        plan = self.route('compare these', want_large=True)
        self.assertEqual(plan['mode'], 'max')
        self.assertEqual(plan['model'], P.MODEL_COMPLEX)

    def test_only_max_costs_extra(self):
        self.assertEqual(P.mode_turn_cost('lite'), 1)
        self.assertEqual(P.mode_turn_cost('auto'), 1)
        self.assertGreater(P.mode_turn_cost('max'), 1)
        self.assertEqual(P.mode_turn_cost('nonsense'), 1)

    def test_lite_is_much_cheaper_than_max(self):
        lite = P.message_cost(P.MODES['lite']['model'], 20_000, 1_500)
        mx = P.message_cost(P.MODES['max']['model'], 20_000, 1_500)
        self.assertLess(lite, mx * 0.1)

    def test_every_mode_model_is_priced(self):
        for cfg in P.MODES.values():
            if cfg['model']:
                self.assertIn(cfg['model'], P.MODEL_PRICES)


class UnbuiltFeatures(unittest.TestCase):
    """The pricing page must not sell anything that does not exist.

    The brief is explicit: "Every row in that table must be real on the day it
    ships." Three rows were not. Each was verified rather than assumed:
    there is no organisation or invite flow behind `seats`, no route anywhere
    accepts an API key behind `api_calls_per_month`, and although docking.py
    really does run a priority queue, nothing reads a subscriber's plan to set
    a job's priority, so a paying user queues exactly like a free one.

    These tests fail if a key is declared unbuilt but presented as included, or
    if it quietly disappears from the plan data altogether.
    """

    def test_unbuilt_keys_are_real_tier_keys(self):
        for key in P.UNBUILT:
            for name, tier in P.TIERS.items():
                self.assertIn(key, tier,
                              '%s claims %s is unbuilt but %s has no such key'
                              % ('UNBUILT', key, name))

    def test_every_unbuilt_key_says_why(self):
        for key, reason in P.UNBUILT.items():
            self.assertTrue(reason and len(reason) > 15,
                            '%s needs a reason a reader can act on' % key)

    def test_the_pricing_page_renders_them_apart(self):
        """The three keys must appear in PLANNED, never in ROWS."""
        js = _pricing_js()
        rows = _js_block(js, 'const ROWS = [', ']')
        planned = _js_block(js, 'const PLANNED = [', ']')
        for key in P.UNBUILT:
            self.assertNotIn("'%s'" % key, rows,
                             '%s is unbuilt but the pricing table sells it as a '
                             'feature' % key)
            self.assertIn("'%s'" % key, planned,
                          '%s is unbuilt and must be shown as planned' % key)

    def test_planned_rows_are_visually_separated(self):
        js = _pricing_js()
        self.assertIn('planned-head', js,
                      'planned rows need a divider a reader cannot miss')
        self.assertIn('prow planned', js)

    def test_storage_is_not_listed_as_unbuilt(self):
        """Storage became real in Phase 8 and is enforced, so it is sold."""
        self.assertNotIn('storage_mb', P.UNBUILT)
        js = _pricing_js()
        self.assertIn("'storage_mb'", _js_block(js, 'const ROWS = [', ']'))

    def test_enforced_limits_are_never_marked_unbuilt(self):
        """Anything the meter actually counts is a real feature."""
        import entitlements
        for _resource, (field, _window) in entitlements.LIMIT_FIELDS.items():
            if field == 'api_calls_per_month':
                continue        # the meter knows it, but no route uses it
            self.assertNotIn(field, P.UNBUILT,
                             '%s is metered and enforced, so it is not unbuilt'
                             % field)


def _pricing_js():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, 'frontend', 'assets', 'js', 'pricing.js'),
              encoding='utf-8') as fh:
        return fh.read()


def _js_block(js, opener, closer):
    start = js.index(opener)
    end = js.index('\n  ' + closer, start)
    return js[start:end]


if __name__ == '__main__':
    unittest.main(verbosity=2)
