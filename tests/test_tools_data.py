"""The public-data tools, with the network stubbed.

Six services are wrapped here and none of them is under this project's
control, so the tests cover the two things that are: the shape this code
hands back, and what it does when a service answers in a way it did not
expect.

The PubChem test is the one that matters most. PubChem renamed its SMILES
properties -- `CanonicalSMILES` became `ConnectivitySMILES`, and the
stereochemistry-bearing `IsomericSMILES` became plain `SMILES` -- and the
rename is silent: a request for the old names still returns HTTP 200, with
the value under the new key. The first version of this module asked for the
old names, found neither, and returned a compound record with no structure in
it. A tool whose entire job is "name to SMILES" was handing back no SMILES
and reporting success.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tools_data as td                                         # noqa: E402


class Stub:
    """Stands in for tools_data._get, keyed by a substring of the URL."""

    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def __call__(self, url, params=None, accept='application/json'):
        self.calls.append((url, params))
        for needle, reply in self.replies.items():
            if needle in url:
                if isinstance(reply, Exception):
                    raise reply
                return reply
        return None


class PubChem(unittest.TestCase):
    def setUp(self):
        self.original = td._get

    def tearDown(self):
        td._get = self.original

    def _props(self, row):
        return {'PropertyTable': {'Properties': [row]}}

    def test_current_property_names(self):
        """What PubChem returns today."""
        td._get = Stub({
            '/property/': self._props({
                'CID': 5291, 'MolecularFormula': 'C29H31N7O',
                'MolecularWeight': '493.6',
                'SMILES': 'CC1=CC=CC=C1',
                'ConnectivitySMILES': 'CC1=CC=CC=C1',
                'InChIKey': 'KTUFNOKKBVMGRW-UHFFFAOYSA-N',
            }),
            '/synonyms/': {'InformationList': {'Information': [
                {'Synonym': ['imatinib', 'Gleevec']}]}},
        })
        out = td.compound_lookup('imatinib')
        self.assertTrue(out['found'])
        self.assertEqual(out['smiles'], 'CC1=CC=CC=C1')
        self.assertEqual(out['formula'], 'C29H31N7O')
        self.assertEqual(out['mw'], 493.6)
        self.assertIn('Gleevec', out['synonyms'])

    def test_former_property_names_still_work(self):
        """A service that renames once can rename back, or serve both."""
        td._get = Stub({'/property/': self._props({
            'CID': 2244, 'CanonicalSMILES': 'CC(=O)OC1=CC=CC=C1C(=O)O',
        })})
        out = td.compound_lookup('aspirin')
        self.assertEqual(out['smiles'], 'CC(=O)OC1=CC=CC=C1C(=O)O')

    def test_isomeric_is_preferred_over_flat(self):
        """Stereochemistry is the difference between two different drugs."""
        td._get = Stub({'/property/': self._props({
            'CID': 1, 'SMILES': 'C[C@H](N)O', 'ConnectivitySMILES': 'CC(N)O',
        })})
        out = td.compound_lookup('x')
        self.assertEqual(out['smiles'], 'C[C@H](N)O')
        self.assertEqual(out['canonical_smiles'], 'CC(N)O')

    def test_a_record_with_no_smiles_at_all_raises_rather_than_lying(self):
        """The regression. Success with no structure is not success."""
        td._get = Stub({'/property/': self._props({
            'CID': 7, 'MolecularFormula': 'C2H6O', 'TotallyNewKey': 'CCO',
        })})
        with self.assertRaises(td.ToolError) as ctx:
            td.compound_lookup('ethanol')
        message = str(ctx.exception)
        self.assertIn('renamed', message)
        self.assertIn('TotallyNewKey', message,
                      'the error should name the keys that did come back, or '
                      'the next rename is another silent debugging session')

    def test_an_unknown_name_is_reported_not_raised(self):
        td._get = Stub({})
        out = td.compound_lookup('zzzqqq')
        self.assertFalse(out['found'])
        self.assertIn('no compound', out['message'])

    def test_an_inchikey_is_routed_to_its_own_namespace(self):
        stub = Stub({'/property/': self._props({'CID': 1, 'SMILES': 'CCO'})})
        td._get = stub
        td.compound_lookup('LFQSCWFLJHTTHZ-UHFFFAOYSA-N')
        self.assertIn('/inchikey/', stub.calls[0][0])

    def test_a_name_is_routed_to_the_name_namespace(self):
        stub = Stub({'/property/': self._props({'CID': 1, 'SMILES': 'CCO'})})
        td._get = stub
        td.compound_lookup('ethanol')
        self.assertIn('/name/', stub.calls[0][0])

    def test_empty_query(self):
        with self.assertRaises(td.ToolError):
            td.compound_lookup('   ')


class Literature(unittest.TestCase):
    def setUp(self):
        self.original = td._get

    def tearDown(self):
        td._get = self.original

    def test_preprints_are_flagged(self):
        """A highly cited preprint is not a peer-reviewed result."""
        td._get = Stub({'/search': {'hitCount': 2, 'resultList': {'result': [
            {'title': 'A preprint', 'pubType': 'Preprint', 'pubYear': '2025',
             'citedByCount': 3, 'id': 'PPR1', 'source': 'PPR',
             'isOpenAccess': 'Y'},
            {'title': 'A paper', 'pubType': 'journal article',
             'pubYear': '2024', 'citedByCount': 90, 'doi': '10.1/x',
             'isOpenAccess': 'N'},
        ]}}})
        out = td.literature('egfr')
        self.assertTrue(out['results'][0]['preprint'])
        self.assertFalse(out['results'][1]['preprint'])
        self.assertTrue(out['results'][0]['open_access'])

    def test_a_doi_becomes_the_link(self):
        td._get = Stub({'/search': {'hitCount': 1, 'resultList': {'result': [
            {'title': 'T', 'doi': '10.1000/abc'}]}}})
        out = td.literature('x')
        self.assertEqual(out['results'][0]['url'], 'https://doi.org/10.1000/abc')

    def test_no_results_is_not_an_error(self):
        td._get = Stub({'/search': {'hitCount': 0, 'resultList': {'result': []}}})
        out = td.literature('x')
        self.assertEqual(out['count'], 0)

    def test_the_limit_is_clamped(self):
        stub = Stub({'/search': {'hitCount': 0, 'resultList': {'result': []}}})
        td._get = stub
        td.literature('x', limit=9999)
        self.assertLessEqual(stub.calls[0][1]['pageSize'], 25)

    def test_empty_query(self):
        with self.assertRaises(td.ToolError):
            td.literature('')


class Trials(unittest.TestCase):
    def setUp(self):
        self.original = td._get

    def tearDown(self):
        td._get = self.original

    def test_the_nested_protocol_section_is_flattened(self):
        td._get = Stub({'/studies': {'totalCount': 1, 'studies': [{
            'protocolSection': {
                'identificationModule': {'nctId': 'NCT01', 'briefTitle': 'A trial'},
                'statusModule': {'overallStatus': 'COMPLETED',
                                 'startDateStruct': {'date': '2020-01'}},
                'designModule': {'phases': ['PHASE3'], 'studyType': 'INTERVENTIONAL',
                                 'enrollmentInfo': {'count': 500}},
                'conditionsModule': {'conditions': ['NSCLC']},
                'armsInterventionsModule': {'interventions': [{'name': 'drug X'}]},
                'sponsorCollaboratorsModule': {'leadSponsor': {'name': 'A Co'}},
            }}]}})
        out = td.clinical_trials('x')
        t = out['trials'][0]
        self.assertEqual(t['nct_id'], 'NCT01')
        self.assertEqual(t['phase'], 'PHASE3')
        self.assertEqual(t['status'], 'COMPLETED')
        self.assertEqual(t['enrollment'], 500)
        self.assertEqual(t['conditions'], ['NSCLC'])
        self.assertEqual(t['interventions'], ['drug X'])
        self.assertEqual(t['url'], 'https://clinicaltrials.gov/study/NCT01')

    def test_a_sparse_study_does_not_crash(self):
        """Registry entries are self-reported and frequently incomplete."""
        td._get = Stub({'/studies': {'studies': [{'protocolSection': {}}]}})
        out = td.clinical_trials('x')
        self.assertEqual(out['count'], 1)
        self.assertIsNone(out['trials'][0]['phase'])

    def test_the_basis_says_registration_is_not_success(self):
        td._get = Stub({'/studies': {'studies': []}})
        out = td.clinical_trials('x')
        self.assertIn('not success', out['basis'])


class DiseaseTargets(unittest.TestCase):
    def setUp(self):
        self.original = td._post_json

    def tearDown(self):
        td._post_json = self.original

    def _reply(self, payload):
        def fake(url, body):
            if 'search' in body.get('query', ''):
                return {'data': {'search': {'hits': [
                    {'id': 'ENSG00000146648', 'name': 'EGFR'}]}}}
            return payload
        return fake

    def test_literature_only_associations_are_flagged(self):
        """A much-discussed target accumulates score with no causal evidence."""
        td._post_json = self._reply({'data': {'target': {
            'id': 'ENSG00000146648', 'approvedSymbol': 'EGFR',
            'approvedName': 'EGF receptor', 'biotype': 'protein_coding',
            'associatedDiseases': {'count': 2, 'rows': [
                {'score': 0.9, 'disease': {'id': 'D1', 'name': 'lung cancer',
                                           'therapeuticAreas': []},
                 'datatypeScores': [{'id': 'genetic_association', 'score': 0.8}]},
                {'score': 0.7, 'disease': {'id': 'D2', 'name': 'cancer',
                                           'therapeuticAreas': []},
                 'datatypeScores': [{'id': 'literature', 'score': 0.9}]},
            ]}}}})
        out = td.disease_associations('EGFR')
        self.assertFalse(out['associations'][0]['literature_only'])
        self.assertTrue(out['associations'][1]['literature_only'])
        self.assertEqual(out['associations'][0]['strongest_hard_evidence'], 0.8)
        self.assertEqual(out['associations'][1]['strongest_hard_evidence'], 0.0)

    def test_a_symbol_is_resolved_to_an_ensembl_id(self):
        td._post_json = self._reply({'data': {'target': {
            'id': 'ENSG00000146648', 'approvedSymbol': 'EGFR',
            'associatedDiseases': {'count': 0, 'rows': []}}}})
        out = td.disease_associations('EGFR')
        self.assertEqual(out['ensembl_id'], 'ENSG00000146648')

    def test_an_unknown_symbol_is_reported(self):
        td._post_json = lambda url, body: {'data': {'search': {'hits': []}}}
        out = td.disease_associations('NOTAGENE')
        self.assertFalse(out['found'])

    def test_empty_query(self):
        with self.assertRaises(td.ToolError):
            td.disease_associations('')


class Domains(unittest.TestCase):
    def setUp(self):
        self.original = td._get

    def tearDown(self):
        td._get = self.original

    def test_domains_sort_before_families(self):
        td._get = Stub({'/interpro/': {'results': [
            {'metadata': {'accession': 'IPR2', 'name': 'A family',
                          'type': 'family'},
             'proteins': [{'entry_protein_locations': [
                 {'fragments': [{'start': 1, 'end': 100}]}]}]},
            {'metadata': {'accession': 'IPR1', 'name': 'Kinase domain',
                          'type': 'domain'},
             'proteins': [{'entry_protein_locations': [
                 {'fragments': [{'start': 712, 'end': 979}]}]}]},
        ]}})
        out = td.protein_domains('P00533')
        self.assertEqual(out['entries'][0]['type'], 'domain')
        self.assertEqual(out['domains'][0]['id'], 'IPR1')
        self.assertEqual(out['domains'][0]['locations'][0],
                         {'start': 712, 'end': 979})

    def test_an_unknown_accession_is_reported(self):
        td._get = Stub({})
        out = td.protein_domains('XXXXX')
        self.assertFalse(out['found'])

    def test_the_accession_is_upper_cased(self):
        stub = Stub({'/interpro/': {'results': []}})
        td._get = stub
        td.protein_domains('p00533')
        self.assertIn('P00533', stub.calls[0][0])


class JunkLigands(unittest.TestCase):
    """Buffers, ions and sugars are not drug-like ligands.

    1MOX carries NAG at a glycosylation site and was reported as having a
    drug-like ligand on the strength of it, which would point someone at an
    empty pocket.
    """

    def test_glycosylation_sugars_are_excluded(self):
        for code in ('NAG', 'BMA', 'MAN', 'FUC'):
            self.assertIn(code, td._JUNK_LIGANDS)

    def test_buffers_and_ions_are_excluded(self):
        for code in ('HOH', 'SO4', 'GOL', 'EDO', 'ZN', 'CL', 'CD'):
            self.assertIn(code, td._JUNK_LIGANDS)

    def test_real_ligands_are_not_in_the_list(self):
        """AQ4 is erlotinib in 1M17; FMM is lapatinib in 1XKK; BEN is 3PTB."""
        for code in ('AQ4', 'FMM', 'BEN', 'STI'):
            self.assertNotIn(code, td._JUNK_LIGANDS)


class Structures(unittest.TestCase):
    """The GraphQL path: one request for every entry and every ligand.

    The REST version needed a call per entry plus one per non-polymer entity,
    about thirty round trips for twenty structures, and the page sat on
    "Working" for over ten seconds. It also read a field,
    `nonpolymer_bound_components`, that does not exist, so every structure
    came back with no ligands.
    """

    def setUp(self):
        self.search = td.requests.post
        self.original_post = td._post_json

    def tearDown(self):
        td.requests.post = self.search
        td._post_json = self.original_post

    def _run(self, entries):
        class Res:
            status_code = 200

            @staticmethod
            def json():
                return {'result_set': [{'identifier': e['rcsb_id']}
                                       for e in entries]}

        td.requests.post = lambda *a, **k: Res()
        td._post_json = lambda url, body: {'data': {'entries': entries}}
        return td.structures_for_target('P00533')

    @staticmethod
    def _entry(pdb_id, resolution, ligands):
        return {
            'rcsb_id': pdb_id,
            'struct': {'title': 'A structure'},
            'rcsb_entry_info': {'resolution_combined': [resolution],
                                'experimental_method': ['X-RAY DIFFRACTION'],
                                'nonpolymer_entity_count': len(ligands),
                                'polymer_entity_count_protein': 1},
            'rcsb_accession_info': {'deposit_date': '2002-01-01'},
            'rcsb_primary_citation': {'pdbx_database_id_DOI': '10.1/x'},
            'nonpolymer_entities': [
                {'nonpolymer_comp': {'chem_comp': {
                    'id': code, 'name': code, 'formula_weight': mw}}}
                for code, mw in ligands],
        }

    def test_a_real_ligand_is_recognised(self):
        """AQ4 is erlotinib in 1M17."""
        out = self._run([self._entry('1M17', 2.6, [('AQ4', 393.4)])])
        s = out['structures'][0]
        self.assertTrue(s['has_drug_like_ligand'])
        self.assertEqual(s['drug_like_ligands'], ['AQ4'])

    def test_glycosylation_and_ions_are_not_ligands(self):
        """1MOX is apo; its NAG is a glycosylation site."""
        out = self._run([self._entry('1MOX', 2.5, [
            ('CL', 35.5), ('CD', 112.4), ('PT', 195.1), ('NAG', 221.2)])])
        s = out['structures'][0]
        self.assertFalse(s['has_drug_like_ligand'])
        self.assertEqual(s['drug_like_ligands'], [])
        # The ligands are still reported; only the verdict excludes them.
        self.assertEqual(len(s['ligands']), 4)

    def test_a_buffer_alongside_a_drug_still_counts_as_bound(self):
        """1XKK carries lapatinib and a phosphate."""
        out = self._run([self._entry('1XKK', 2.4, [
            ('FMM', 581.1), ('PO4', 95.0)])])
        self.assertEqual(out['structures'][0]['drug_like_ligands'], ['FMM'])

    def test_an_apo_structure_is_flagged_as_such(self):
        out = self._run([self._entry('1M14', 2.6, [])])
        self.assertFalse(out['structures'][0]['has_drug_like_ligand'])

    def test_sorted_by_resolution_with_unknowns_last(self):
        out = self._run([self._entry('A', None, []),
                         self._entry('B', 2.8, []),
                         self._entry('C', 1.9, [])])
        self.assertEqual([s['pdb_id'] for s in out['structures']],
                         ['C', 'B', 'A'])

    def test_the_doi_field_casing(self):
        """`pdbx_database_id_DOI`; the REST spelling is undefined in GraphQL."""
        out = self._run([self._entry('1M17', 2.6, [])])
        self.assertEqual(out['structures'][0]['doi'], '10.1/x')

    def test_a_graphql_error_is_raised_not_swallowed(self):
        self.original_post = td._post_json
        td._post_json = lambda url, body: {
            'errors': [{'message': "Field 'x' is undefined"}]}
        with self.assertRaises(td.ToolError) as ctx:
            td._rcsb_graphql(['1M17'])
        self.assertIn('undefined', str(ctx.exception))


class ErrorHandling(unittest.TestCase):
    def test_a_404_becomes_none_not_an_exception(self):
        """A service saying "no such record" is an answer."""
        import requests

        class Res:
            status_code = 404
            text = ''

            def json(self):
                return {}

        original = requests.get
        requests.get = lambda *a, **k: Res()
        try:
            self.assertIsNone(td._get('https://example.org/x'))
        finally:
            requests.get = original

    def test_a_timeout_says_whose_fault_it_is(self):
        import requests
        original = requests.get

        def boom(*a, **k):
            raise requests.Timeout()

        requests.get = boom
        try:
            with self.assertRaises(td.ToolError) as ctx:
                td._get('https://www.ebi.ac.uk/x')
            self.assertIn('www.ebi.ac.uk', str(ctx.exception))
        finally:
            requests.get = original

    def test_rate_limiting_is_named_as_such(self):
        import requests

        class Res:
            status_code = 429
            text = ''

            def json(self):
                return {}

        original = requests.get
        requests.get = lambda *a, **k: Res()
        try:
            with self.assertRaises(td.ToolError) as ctx:
                td._get('https://pubchem.ncbi.nlm.nih.gov/x')
            self.assertIn('rate-limiting', str(ctx.exception))
        finally:
            requests.get = original


if __name__ == '__main__':
    unittest.main(verbosity=2)
