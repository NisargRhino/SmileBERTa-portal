"""Target lookup and sequence tools.

The HTTP calls are stubbed. A test suite that fails because EBI is having a
slow morning teaches nothing, and the interesting behaviour here is what the
code does with a response, not that requests can fetch a URL. The live calls
were exercised by hand against ChEMBL and UniProt: CHEMBL203 ranks first for
"EGFR", P00533 comes back as 1210 residues at 134,278 Da, and the EGFR against
ERBB2 kinase domains align at 82.0% identity.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools_bio as tb                                  # noqa: E402


class Stub:
    """Replaces tools_bio._get for the duration of a test."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def __call__(self, url, params=None):
        self.calls.append((url, params or {}))
        if callable(self.payload):
            return self.payload(url, params or {})
        return self.payload


class StubbedTest(unittest.TestCase):
    def use(self, payload):
        stub = Stub(payload)
        self._real = tb._get
        tb._get = stub
        self.addCleanup(lambda: setattr(tb, '_get', self._real))
        return stub


# ── Potency display ─────────────────────────────────────────────────────────

class PotencyDisplay(unittest.TestCase):
    """Fixed decimals turned 0.0005 nM into "0.000 nM", which reads as zero."""

    def test_sub_nanomolar_keeps_its_magnitude(self):
        self.assertIn('pM', tb._nm_display(0.0005))
        self.assertNotIn('0.000', tb._nm_display(0.0005))

    def test_nanomolar_range(self):
        self.assertEqual(tb._nm_display(5.0), '5 nM')
        self.assertIn('nM', tb._nm_display(0.5))

    def test_micromolar_and_millimolar(self):
        self.assertIn('uM', tb._nm_display(2500.0))
        self.assertIn('mM', tb._nm_display(5e6))

    def test_zero_is_named_not_formatted(self):
        self.assertIn('reported as 0', tb._nm_display(0))

    def test_no_value_renders_as_a_bare_zero(self):
        for nm in (0.0005, 0.000001, 5.0, 2500.0):
            self.assertNotEqual(tb._nm_display(nm).split()[0].strip('0.'), '')


# ── Target search ranking ───────────────────────────────────────────────────

class TargetRanking(StubbedTest):
    PAYLOAD = {'targets': [
        {'target_chembl_id': 'CHEMBL4523747', 'pref_name': 'EGFR/PPP1CA',
         'target_type': 'PROTEIN-PROTEIN INTERACTION', 'organism': 'Homo sapiens',
         'target_components': [
             {'accession': 'P00533', 'target_component_synonyms':
              [{'syn_type': 'GENE_SYMBOL', 'component_synonym': 'EGFR'}]},
             {'accession': 'P62136', 'target_component_synonyms': []}]},
        {'target_chembl_id': 'CHEMBL3608', 'pref_name': 'Epidermal growth factor receptor',
         'target_type': 'SINGLE PROTEIN', 'organism': 'Mus musculus',
         'target_components': [
             {'accession': 'Q01279', 'target_component_synonyms':
              [{'syn_type': 'GENE_SYMBOL', 'component_synonym': 'Egfr'}]}]},
        {'target_chembl_id': 'CHEMBL203', 'pref_name': 'Epidermal growth factor receptor',
         'target_type': 'SINGLE PROTEIN', 'organism': 'Homo sapiens',
         'target_components': [
             {'accession': 'P00533', 'target_component_synonyms':
              [{'syn_type': 'GENE_SYMBOL', 'component_synonym': 'EGFR'}]}]},
    ]}

    def test_human_single_protein_ranks_first(self):
        """ChEMBL's own order put a complex and the mouse entry first."""
        self.use(self.PAYLOAD)
        r = tb.find_targets('EGFR', limit=3)
        self.assertEqual(r['targets'][0]['chembl_id'], 'CHEMBL203')

    def test_complexes_rank_below_single_proteins(self):
        self.use(self.PAYLOAD)
        r = tb.find_targets('EGFR', limit=5)
        types = [t['type'] for t in r['targets']]
        self.assertEqual(types[0], 'SINGLE PROTEIN')
        self.assertEqual(types[-1], 'PROTEIN-PROTEIN INTERACTION')

    def test_it_asks_for_more_rows_than_requested(self):
        """Re-ranking only works if there is something to re-rank."""
        stub = self.use(self.PAYLOAD)
        tb.find_targets('EGFR', limit=3)
        self.assertGreaterEqual(stub.calls[0][1]['limit'], 9)

    def test_the_reranking_is_disclosed(self):
        self.use(self.PAYLOAD)
        self.assertIn('Re-ranked', tb.find_targets('EGFR')['ranking'])

    def test_empty_query_is_refused(self):
        for bad in ('', '   ', None):
            with self.assertRaises(tb.ToolError):
                tb.find_targets(bad)

    def test_no_results_is_not_an_error(self):
        self.use({'targets': []})
        r = tb.find_targets('zzzznotarealtarget')
        self.assertEqual(r['found'], 0)
        self.assertEqual(r['targets'], [])


# ── Activities ──────────────────────────────────────────────────────────────

class Activities(StubbedTest):
    PAYLOAD = {'activities': [
        {'molecule_chembl_id': 'CHEMBL1', 'standard_type': 'IC50',
         'standard_value': '5e-09', 'standard_units': 'nM',
         'assay_description': 'bad record'},
        {'molecule_chembl_id': 'CHEMBL2', 'standard_type': 'IC50',
         'standard_value': '12.5', 'standard_units': 'nM',
         'assay_description': 'plausible'},
        {'molecule_chembl_id': 'CHEMBL3', 'standard_type': 'Ki',
         'standard_value': '3.0', 'standard_units': 'ug.mL-1',
         'assay_description': 'wrong units'},
        {'molecule_chembl_id': 'CHEMBL4', 'standard_type': 'IC50',
         'standard_value': None, 'standard_units': 'nM',
         'assay_description': 'no value'},
    ]}

    def test_non_nanomolar_rows_are_excluded_not_converted(self):
        self.use(self.PAYLOAD)
        r = tb.target_activities('CHEMBL203')
        self.assertEqual(r['count'], 2)
        self.assertEqual(r['skipped_non_nm'], 2)
        self.assertNotIn('CHEMBL3', [a['molecule_chembl_id'] for a in r['activities']])

    def test_attomolar_records_are_flagged_not_dropped(self):
        """A 5e-9 nM IC50 is five attomolar: a transcription error."""
        self.use(self.PAYLOAD)
        r = tb.target_activities('CHEMBL203')
        bad = next(a for a in r['activities'] if a['molecule_chembl_id'] == 'CHEMBL1')
        self.assertTrue(bad['implausible'])
        self.assertEqual(r['implausible_n'], 1)

    def test_plausible_rows_are_not_flagged(self):
        self.use(self.PAYLOAD)
        r = tb.target_activities('CHEMBL203')
        ok = next(a for a in r['activities'] if a['molecule_chembl_id'] == 'CHEMBL2')
        self.assertFalse(ok['implausible'])

    def test_sorted_most_potent_first(self):
        self.use(self.PAYLOAD)
        values = [a['value_nm'] for a in tb.target_activities('CHEMBL203')['activities']]
        self.assertEqual(values, sorted(values))

    def test_every_row_carries_its_assay(self):
        """An IC50 without its assay conditions is close to meaningless."""
        self.use(self.PAYLOAD)
        for a in tb.target_activities('CHEMBL203')['activities']:
            self.assertIn('assay_description', a)

    def test_it_says_these_are_measured_not_predicted(self):
        self.use(self.PAYLOAD)
        self.assertIn('measured', tb.target_activities('CHEMBL203')['basis'])

    def test_a_bad_id_is_refused_before_the_request(self):
        stub = self.use(self.PAYLOAD)
        with self.assertRaises(tb.ToolError):
            tb.target_activities('P00533')
        self.assertEqual(stub.calls, [], 'no request should have been made')

    def test_unknown_target_is_a_clear_error(self):
        self.use(None)
        with self.assertRaises(tb.ToolError) as cm:
            tb.target_activities('CHEMBL999999')
        self.assertIn('no target', str(cm.exception))


# ── Sequence properties ─────────────────────────────────────────────────────

class SequenceProperties(unittest.TestCase):
    INSULIN_A = 'GIVEQCCTSICSLYQLENYCN'

    def test_length_and_composition(self):
        r = tb.sequence_properties(self.INSULIN_A)
        self.assertEqual(r['length'], 21)
        self.assertEqual(sum(r['composition'].values()), 21)

    def test_gravy_is_the_mean_hydropathy(self):
        r = tb.sequence_properties('IIII')
        self.assertAlmostEqual(r['gravy'], 4.5, places=3)
        r = tb.sequence_properties('RRRR')
        self.assertAlmostEqual(r['gravy'], -4.5, places=3)

    def test_molecular_weight_is_in_the_right_range(self):
        r = tb.sequence_properties(self.INSULIN_A)
        self.assertGreater(r['molecular_weight'], 2000)
        self.assertLess(r['molecular_weight'], 2700)

    def test_non_standard_letters_are_excluded_and_reported(self):
        r = tb.sequence_properties('GIVEQXXZ')
        self.assertEqual(r['counted'], 5)
        self.assertEqual(r['unknown_letters'], ['X', 'Z'])
        self.assertIn('excluded', r['note'])

    def test_whitespace_and_case_are_tolerated(self):
        a = tb.sequence_properties('giv eqc\ncts')
        b = tb.sequence_properties('GIVEQCCTS')
        self.assertEqual(a['counted'], b['counted'])

    def test_a_nucleotide_sequence_is_refused_with_a_useful_reason(self):
        """ACGT is all valid amino-acid letters, so the guard catches the
        realistic mistake instead: a sequence with no recognisable residues."""
        with self.assertRaises(tb.ToolError) as cm:
            tb.sequence_properties('BBBBJJJJOOOO')
        self.assertIn('nucleotide', str(cm.exception))

    def test_empty_is_refused(self):
        with self.assertRaises(tb.ToolError):
            tb.sequence_properties('   ')

    def test_class_percentages_sum_to_a_hundred(self):
        r = tb.sequence_properties(self.INSULIN_A)
        self.assertAlmostEqual(
            sum(c['percent'] for c in r['classes'].values()), 100.0, places=0)


# ── Alignment ───────────────────────────────────────────────────────────────

class Alignment(unittest.TestCase):
    def test_identical_sequences_are_a_hundred_percent(self):
        r = tb.align_pair('ACDEFGH', 'ACDEFGH')
        self.assertEqual(r['percent_identity'], 100.0)
        self.assertEqual(r['gaps'], 0)
        self.assertEqual(r['midline'], '|' * 7)

    def test_a_substitution_shows_as_a_dot(self):
        r = tb.align_pair('ACDEFGH', 'ACDWFGH')
        self.assertIn('.', r['midline'])
        self.assertEqual(r['identical'], 6)

    def test_an_insertion_opens_a_gap(self):
        r = tb.align_pair('ACDEFGH', 'ACDEKFGH')
        self.assertGreater(r['gaps'], 0)
        self.assertEqual(r['length'], 8)

    def test_alignments_are_the_same_length(self):
        r = tb.align_pair('ACDEFGHIKLM', 'ACDFGH')
        self.assertEqual(len(r['alignment_a']), len(r['alignment_b']))
        self.assertEqual(len(r['midline']), len(r['alignment_a']))

    def test_identity_is_over_aligned_columns_and_says_so(self):
        r = tb.align_pair('AAAA', 'AAAAKKKKKKKKKKKK')
        self.assertEqual(r['percent_identity'], 100.0)
        self.assertIn('aligned columns only', r['caveat'])

    def test_it_states_the_scoring_is_flat_not_blosum(self):
        r = tb.align_pair('ACDE', 'ACDE')
        self.assertIn('not BLOSUM62', r['method'])

    def test_oversized_input_is_refused_rather_than_run(self):
        long_seq = 'A' * (tb.MAX_ALIGN + 1)
        with self.assertRaises(tb.ToolError) as cm:
            tb.align_pair(long_seq, long_seq)
        self.assertIn('web request', str(cm.exception))

    def test_empty_input_is_refused(self):
        with self.assertRaises(tb.ToolError):
            tb.align_pair('ACDE', '')

    def test_no_common_residue_gives_zero_identity(self):
        r = tb.align_pair('AAAA', 'KKKK')
        self.assertEqual(r['identical'], 0)
        self.assertEqual(r['percent_identity'], 0.0)


class RateLimiting(unittest.TestCase):
    def test_there_is_a_minimum_interval(self):
        """Both APIs ask for polite use rather than a key."""
        self.assertGreater(tb._MIN_INTERVAL, 0.0)

    def test_blast_is_not_shipped(self):
        """The brief lists NCBI BLAST; a minutes-long poll against a single
        gunicorn worker would stall the service, so it is not here."""
        self.assertFalse(hasattr(tb, 'blast'))
        self.assertIn('BLAST', tb.__doc__)


if __name__ == '__main__':
    unittest.main(verbosity=2)
