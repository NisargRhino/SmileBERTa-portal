"""Signed queue tickets: the thing that made `docking_queue` real.

The docking host has no database, so it cannot know who is calling or what
they pay. That is the entire reason "priority queue" sat in pricing.UNBUILT
with the row struck through. The API signs a band, the browser carries it,
the host verifies it.

These tests care about one property above all: a ticket can never grant more
than it proves, and every failure is the free band. A bug in the other
direction would hand every anonymous visitor a paid queue position, which is
both a lie on the pricing page and unfair to the people who paid.
"""
import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ['DOCK_TICKET_SECRET'] = 'test-secret-not-a-real-one'

import dock_ticket                                         # noqa: E402
import docking                                             # noqa: E402


class BandsMatchTheQueue(unittest.TestCase):
    def test_the_bands_are_dockings_bands(self):
        """Two modules naming the same number must not drift apart."""
        self.assertEqual(dock_ticket.BAND_PAID, docking.PRIORITY_PAID)
        self.assertEqual(dock_ticket.BAND_FREE, docking.PRIORITY_FREE)

    def test_paid_runs_before_free(self):
        self.assertLess(dock_ticket.BAND_PAID, dock_ticket.BAND_FREE)

    def test_validation_runs_behind_everyone(self):
        """A self-check must never delay somebody's real work."""
        self.assertGreater(docking.PRIORITY_VALIDATION, docking.PRIORITY_FREE)


class RoundTrip(unittest.TestCase):
    def test_a_paid_ticket_grants_the_paid_band(self):
        t = dock_ticket.issue(dock_ticket.BAND_PAID)
        self.assertEqual(dock_ticket.band_of(t), dock_ticket.BAND_PAID)

    def test_a_free_ticket_grants_the_free_band(self):
        t = dock_ticket.issue(dock_ticket.BAND_FREE)
        self.assertEqual(dock_ticket.band_of(t), dock_ticket.BAND_FREE)

    def test_it_names_nobody(self):
        """A queue ticket is not an identity, and must not carry one."""
        t = dock_ticket.issue(dock_ticket.BAND_PAID)
        self.assertNotIn('@', t)
        self.assertEqual(len(t.split('.')), 4)

    def test_an_unknown_band_is_refused_at_issue(self):
        for bad in (1, 5, -1, 999):
            with self.assertRaises(ValueError):
                dock_ticket.issue(bad)


class EveryFailureIsTheFreeBand(unittest.TestCase):
    """The property the whole design rests on."""

    def test_no_ticket(self):
        for bad in (None, '', 0, [], {}):
            self.assertEqual(dock_ticket.band_of(bad), dock_ticket.BAND_FREE)

    def test_a_forged_signature(self):
        t = dock_ticket.issue(dock_ticket.BAND_PAID)
        payload, sig = t.rsplit('.', 1)
        self.assertEqual(dock_ticket.band_of(payload + '.' + 'x' * len(sig)),
                         dock_ticket.BAND_FREE)

    def test_upgrading_the_band_breaks_the_signature(self):
        """The obvious attack: take a free ticket and change the 10 to a 0."""
        t = dock_ticket.issue(dock_ticket.BAND_FREE)
        parts = t.split('.')
        parts[0] = str(dock_ticket.BAND_PAID)
        self.assertEqual(dock_ticket.band_of('.'.join(parts)),
                         dock_ticket.BAND_FREE)

    def test_extending_the_expiry_breaks_the_signature(self):
        t = dock_ticket.issue(dock_ticket.BAND_PAID)
        parts = t.split('.')
        parts[1] = str(int(parts[1]) + 86400)
        self.assertEqual(dock_ticket.band_of('.'.join(parts)),
                         dock_ticket.BAND_FREE)

    def test_an_expired_ticket(self):
        t = dock_ticket.issue(dock_ticket.BAND_PAID,
                              now=time.time() - dock_ticket.TTL_SECONDS - 60)
        self.assertEqual(dock_ticket.band_of(t), dock_ticket.BAND_FREE)

    def test_a_ticket_for_another_audience(self):
        """Signed by us, but not for this service."""
        exp = int(time.time() + 600)
        payload = '%d.%d.%s' % (dock_ticket.BAND_PAID, exp, 'something-else')
        forged = '%s.%s' % (payload, dock_ticket._sign(payload))
        self.assertEqual(dock_ticket.band_of(forged), dock_ticket.BAND_FREE)

    def test_a_malformed_ticket(self):
        for bad in ('a.b.c.d', '0.notanumber.dock.sig', 'nodots',
                    '0.1.dock', '0.1.dock.sig.extra'):
            self.assertEqual(dock_ticket.band_of(bad), dock_ticket.BAND_FREE)

    def test_a_ticket_signed_with_another_secret(self):
        real = dock_ticket.SECRET
        try:
            dock_ticket.SECRET = 'a-different-secret'
            forged = dock_ticket.issue(dock_ticket.BAND_PAID)
        finally:
            dock_ticket.SECRET = real
        self.assertEqual(dock_ticket.band_of(forged), dock_ticket.BAND_FREE)


class NoSecretConfigured(unittest.TestCase):
    """A deployment with no secret must degrade honestly, not generously."""

    def setUp(self):
        self._real = dock_ticket.SECRET
        dock_ticket.SECRET = ''

    def tearDown(self):
        dock_ticket.SECRET = self._real

    def test_nothing_is_issued(self):
        self.assertIsNone(dock_ticket.issue(dock_ticket.BAND_PAID))
        self.assertFalse(dock_ticket.available())

    def test_an_otherwise_valid_ticket_is_ignored(self):
        dock_ticket.SECRET = self._real
        t = dock_ticket.issue(dock_ticket.BAND_PAID)
        dock_ticket.SECRET = ''
        self.assertEqual(dock_ticket.band_of(t), dock_ticket.BAND_FREE)


class ThePricingTableStillTellsTheTruth(unittest.TestCase):
    def test_the_queue_row_stays_unbuilt_until_it_is_configured(self):
        """Built is not working.

        The code is finished and tested, but both services need the same
        DOCK_TICKET_SECRET before the host can verify anything, and until then
        every job takes the free band. The pricing page must keep saying so.
        Delete this test and the UNBUILT entry together, on the day the secret
        is set, and not before.
        """
        from config import pricing
        self.assertIn('docking_queue', pricing.UNBUILT)
        self.assertIn('DOCK_TICKET_SECRET', pricing.UNBUILT['docking_queue'])

    def test_the_paid_tiers_are_the_ones_marked_priority(self):
        from config import pricing
        self.assertEqual(pricing.TIERS['free']['docking_queue'], 'standard')
        for plan in ('researcher', 'lab'):
            self.assertEqual(pricing.TIERS[plan]['docking_queue'], 'priority')


if __name__ == '__main__':
    unittest.main(verbosity=2)
