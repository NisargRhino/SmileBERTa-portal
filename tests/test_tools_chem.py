"""Phase 7 part two: matched pairs, scaffolds, pockets, interaction prints.

The memory tests here are not decoration. Keeping the reference library as
parsed RDKit molecules measured at 246 MB resident, on a service that idles
near 404 MB against a 512 MB tier, so the first similarity search in
production would have OOMed the whole API. The library now holds canonical
SMILES and fingerprints, and molecules are parsed per query and released.
`test_library_holds_no_parsed_molecules` is what stops that regressing.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem, RDLogger                        # noqa: E402

RDLogger.DisableLog('rdApp.*')

import tools_chem as tc                                 # noqa: E402
import tools_extra as te                                # noqa: E402

LIBRARY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'drug_classification_data_df.csv')

ASPIRIN = 'CC(=O)Oc1ccccc1C(=O)O'
IBUPROFEN = 'CC(C)Cc1ccc(cc1)C(C)C(=O)O'


class LibraryFootprint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        te._load_library(LIBRARY)

    def test_library_holds_no_parsed_molecules(self):
        """The regression guard: nothing in the cache may be an RDKit Mol."""
        for key, value in te._library.items():
            if not isinstance(value, list):
                continue
            for item in value[:200]:
                self.assertNotIsInstance(
                    item, Chem.Mol,
                    '_library[%r] holds parsed molecules again; that cost '
                    '246 MB and would OOM the API' % key)

    def test_library_is_smiles_and_fingerprints(self):
        self.assertIsInstance(te._library['smiles'][0], str)
        self.assertEqual(len(te._library['smiles']), len(te._library['fps']))
        self.assertEqual(len(te._library['smiles']), len(te._library['names']))

    def test_stored_smiles_are_canonical(self):
        """Hits are reported straight from the cache, so they must be canonical."""
        for smi in te._library['smiles'][:50]:
            mol = Chem.MolFromSmiles(smi)
            self.assertIsNotNone(mol, smi)
            self.assertEqual(smi, Chem.MolToSmiles(mol))


class SearchStillWorks(unittest.TestCase):
    """The memory fix must not have changed a single answer."""

    def test_similarity_finds_an_exact_match_at_one(self):
        r = te.similarity_search('c1ccccc1C(=O)O', LIBRARY, top=5)
        self.assertTrue(r['hits'])
        self.assertEqual(r['hits'][0]['similarity'], 1.0)
        self.assertEqual(r['searched'], len(te._library['smiles']))

    def test_substructure_counts_matches(self):
        r = te.substructure_search('c1ccccc1', LIBRARY, top=5)
        self.assertTrue(r['hits'])
        self.assertGreaterEqual(r['hits'][0]['matches'], 1)

    def test_substructure_rejects_bad_smarts(self):
        with self.assertRaises(te.ToolError):
            te.substructure_search('not a smarts [[[', LIBRARY)


class MatchedPairs(unittest.TestCase):
    def test_aspirin_finds_salicylic_acid(self):
        """The deacetylation is the textbook pair and must be found."""
        r = tc.matched_pairs(ASPIRIN, LIBRARY, top=25)
        found = {p['smiles'] for p in r['pairs']}
        self.assertIn('O=C(O)c1ccccc1O', found,
                      'salicylic acid is one acetyl removal from aspirin')

    def test_the_transform_is_recorded_both_sides(self):
        r = tc.matched_pairs(ASPIRIN, LIBRARY, top=25)
        pair = next(p for p in r['pairs'] if p['smiles'] == 'O=C(O)c1ccccc1O')
        self.assertIn('>>', pair['transform'])
        self.assertTrue(pair['from'])
        self.assertTrue(pair['to'])
        self.assertNotEqual(pair['from'], pair['to'])

    def test_property_deltas_are_signed_and_correct(self):
        r = tc.matched_pairs(ASPIRIN, LIBRARY, top=25)
        pair = next(p for p in r['pairs'] if p['smiles'] == 'O=C(O)c1ccccc1O')
        # Losing an acetyl (C2H2O, 42.04) must show as a negative mass change.
        self.assertLess(pair['delta']['mw'], 0)
        self.assertAlmostEqual(pair['delta']['mw'], -42.0, delta=0.5)

    def test_no_activity_delta_is_invented(self):
        """There is no assay data here, so none may be reported."""
        r = tc.matched_pairs(IBUPROFEN, LIBRARY, top=10)
        blob = repr(r).lower()
        for word in ('ic50', 'ki ', 'pic50', 'activity_delta', 'potency'):
            self.assertNotIn(word, blob,
                             'a measured-activity field appeared where there '
                             'is no measured activity')
        self.assertIn('computed from structure', r['basis'])

    def test_the_query_is_never_its_own_pair(self):
        r = tc.matched_pairs(ASPIRIN, LIBRARY, top=50)
        self.assertNotIn(r['query'], {p['smiles'] for p in r['pairs']})

    def test_prefilter_is_disclosed(self):
        """The result must say it searched neighbours, not everything."""
        r = tc.matched_pairs(ASPIRIN, LIBRARY, top=5)
        self.assertLess(r['fragmented'], r['searched'])
        self.assertIn('prefiltered', r['recall_note'])

    def test_tiny_molecules_are_refused_with_a_reason(self):
        with self.assertRaises(tc.ToolError) as cm:
            tc.matched_pairs('CCO', LIBRARY)
        self.assertIn('heavy atoms', str(cm.exception))

    def test_bad_smiles_is_refused(self):
        with self.assertRaises(tc.ToolError):
            tc.matched_pairs('not-a-molecule', LIBRARY)

    def test_single_cut_fragmentation_is_indexed(self):
        """A single cut has an empty core; reading only non-empty cores
        returned no pairs at all, which is how this shipped first."""
        mol = Chem.MolFromSmiles(ASPIRIN)
        index = tc._fragment_index(mol, 1)
        self.assertTrue(index, 'single-cut fragmentations must be indexed')


class Scaffolds(unittest.TestCase):
    def test_aromatic_acids_share_benzene(self):
        r = tc.scaffold_analysis([ASPIRIN, 'c1ccccc1C(=O)O', 'O=C(O)c1ccccc1O'])
        self.assertEqual(r['distinct_scaffolds'], 1)
        self.assertEqual(r['scaffolds'][0]['scaffold'], 'c1ccccc1')
        self.assertEqual(r['scaffolds'][0]['count'], 3)

    def test_acyclic_molecules_are_counted_not_invented(self):
        """Ethanol has no ring system, so it has no Murcko scaffold."""
        r = tc.scaffold_analysis(['CCO', 'CCCC', ASPIRIN])
        self.assertEqual(r['acyclic'], 2)
        self.assertEqual(r['distinct_scaffolds'], 1)
        for row in r['scaffolds']:
            self.assertTrue(row['scaffold'], 'an empty scaffold was reported')

    def test_unparsed_input_is_reported_not_silently_dropped(self):
        r = tc.scaffold_analysis([ASPIRIN, 'not-a-molecule'])
        self.assertEqual(r['unparsed_n'], 1)
        self.assertIn('not-a-molecule', r['unparsed'])

    def test_generic_scaffold_merges_heteroatom_variants(self):
        r = tc.scaffold_analysis(['c1ccncc1C(=O)O', 'c1ccccc1C(=O)O'])
        self.assertEqual(r['distinct_scaffolds'], 2, 'pyridine is not benzene')
        self.assertEqual(r['distinct_generic'], 1,
                         'the generic form must merge them')

    def test_a_string_of_smiles_is_accepted(self):
        r = tc.scaffold_analysis('%s\n%s' % (ASPIRIN, IBUPROFEN))
        self.assertEqual(r['molecules'], 2)

    def test_empty_input_is_refused(self):
        with self.assertRaises(tc.ToolError):
            tc.scaffold_analysis([])

    def test_singletons_are_counted(self):
        r = tc.scaffold_analysis([ASPIRIN, 'c1ccc2ccccc2c1C(=O)O'])
        self.assertGreaterEqual(r['singletons'], 1)


class RGroups(unittest.TestCase):
    def test_decomposition_against_a_core(self):
        r = tc.r_groups([ASPIRIN, 'O=C(O)c1ccccc1O', 'Nc1ccccc1C(=O)O'],
                        'c1ccccc1')
        self.assertEqual(r['matched'], 3)
        self.assertTrue(r['labels'])
        for row in r['rows']:
            self.assertIn('groups', row)

    def test_a_core_nothing_matches_is_refused(self):
        with self.assertRaises(tc.ToolError) as cm:
            tc.r_groups([ASPIRIN], 'C1CCCCCCCCC1')
        self.assertIn('contain that core', str(cm.exception))

    def test_bad_core_is_refused(self):
        with self.assertRaises(tc.ToolError):
            tc.r_groups([ASPIRIN], '[[[not parseable')


class InteractionFingerprints(unittest.TestCase):
    CONTACTS = [
        {'residue': 'ASP189', 'type': 'hbond_donor'},
        {'residue': 'ASP189', 'type': 'salt bridge'},
        {'residue': 'GLY216', 'type': 'hydrophobic'},
        {'residue': 'TRP215', 'type': 'pi-stacking'},
    ]

    def test_bits_are_per_residue_and_typed(self):
        r = tc.interaction_fingerprint(self.CONTACTS)
        self.assertEqual(r['interacting_residues'], 3)
        self.assertEqual(r['length'], 3 * len(tc.IFP_TYPES))
        self.assertEqual(set(r['bits']) - {'0', '1'}, set())

    def test_a_residue_with_two_contacts_sets_two_bits(self):
        r = tc.interaction_fingerprint(self.CONTACTS)
        asp = next(x for x in r['residues'] if x['residue'] == 'ASP189')
        self.assertEqual(asp['hbond_donor'], 1)
        self.assertEqual(asp['cation'], 1)
        self.assertEqual(asp['total'], 2)

    def test_unknown_contact_types_do_not_crash(self):
        r = tc.interaction_fingerprint([{'residue': 'X1', 'type': 'mystery'}])
        self.assertEqual(r['interacting_residues'], 0)

    def test_junk_input_is_refused(self):
        for junk in ('string', 7, None, {}):
            with self.assertRaises(tc.ToolError):
                tc.interaction_fingerprint(junk)

    def test_it_says_it_is_not_prolif(self):
        r = tc.interaction_fingerprint(self.CONTACTS)
        self.assertIn('not ProLIF', r['not_prolif'])

    def test_identical_prints_are_tanimoto_one(self):
        a = tc.interaction_fingerprint(self.CONTACTS)
        self.assertEqual(tc.compare_fingerprints(a, a)['tanimoto'], 1.0)

    def test_comparing_different_residue_sets_is_refused(self):
        a = tc.interaction_fingerprint(self.CONTACTS)
        b = tc.interaction_fingerprint([{'residue': 'X1', 'type': 'hydrophobic'}])
        with self.assertRaises(tc.ToolError) as cm:
            tc.compare_fingerprints(a, b)
        self.assertIn('different residue sets', str(cm.exception))

    def test_two_empty_prints_give_none_not_one(self):
        """No shared bits is not perfect agreement."""
        a = {'bits': '0000'}
        self.assertIsNone(tc.compare_fingerprints(a, {'bits': '0000'})['tanimoto'])

    def test_partial_overlap(self):
        r = tc.compare_fingerprints({'bits': '1100'}, {'bits': '1010'})
        self.assertEqual(r['shared'], 1)
        self.assertEqual(r['either'], 3)
        self.assertEqual(r['only_a'], 1)
        self.assertEqual(r['only_b'], 1)


class Pockets(unittest.TestCase):
    def test_too_small_a_structure_is_refused(self):
        with self.assertRaises(tc.ToolError) as cm:
            tc.find_pockets('ATOM      1  CA  ALA A   1      0.000   0.000   0.000\n')
        self.assertIn('fewer', str(cm.exception))

    def test_hydrogens_and_waters_are_ignored(self):
        lines = []
        for i in range(60):
            lines.append('ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C'
                         % (i + 1, i + 1, i * 2.0, 0.0, 0.0))
        lines.append('HETATM  999  O   HOH A 500       0.000   0.000   0.000  1.00  0.00           O')
        lines.append('ATOM    998  H   ALA A   1       0.500   0.000   0.000  1.00  0.00           H')
        atoms = tc._pdb_heavy_atoms('\n'.join(lines))
        self.assertEqual(len(atoms), 60, 'water and hydrogen must be dropped')

    def test_it_says_it_is_not_fpocket(self):
        """The brief specified fpocket; this is not fpocket and must say so."""
        import inspect
        self.assertIn('not_fpocket', inspect.getsource(tc.find_pockets))


class ComparingTwoPoses(unittest.TestCase):
    """compare_poses, which is what the page can actually reach.

    `compare_fingerprints` takes two finished fingerprints and refuses when
    their lengths differ. From a form that is almost always, because each
    fingerprint is ordered over only the residues its own pose touched. These
    tests pin the thing that fixes it: both sides built over the union.
    """

    A = [{'residue': 'MET793', 'type': 'hbond'},
         {'residue': 'LEU718', 'type': 'hydrophobic'},
         {'residue': 'THR790', 'type': 'hbond'}]
    B = [{'residue': 'MET793', 'type': 'hbond'},
         {'residue': 'LYS745', 'type': 'salt'}]

    def test_disjoint_residue_sets_still_compare(self):
        """The whole point: independently built fingerprints would refuse."""
        with self.assertRaises(tc.ToolError):
            tc.compare_fingerprints(tc.interaction_fingerprint(self.A),
                                    tc.interaction_fingerprint(self.B))
        r = tc.compare_poses(self.A, self.B)
        self.assertEqual(r['first']['length'], r['second']['length'])

    def test_a_pose_against_itself_is_one(self):
        self.assertEqual(tc.compare_poses(self.A, self.A)['tanimoto'], 1.0)

    def test_residues_are_split_three_ways(self):
        r = tc.compare_poses(self.A, self.B)
        self.assertEqual(r['shared_residues'], ['MET793'])
        self.assertEqual(sorted(r['residues_only_first']), ['LEU718', 'THR790'])
        self.assertEqual(r['residues_only_second'], ['LYS745'])

    def test_the_union_order_is_reported(self):
        """Without the order the bit string cannot be read back."""
        r = tc.compare_poses(self.A, self.B)
        self.assertEqual(r['residue_order'],
                         ['MET793', 'LEU718', 'THR790', 'LYS745'])

    def test_nothing_to_compare_is_refused(self):
        for bad in ([], 'MET793', None):
            with self.assertRaises(tc.ToolError):
                tc.compare_poses(bad, self.B)

    def test_it_does_not_claim_which_pose_is_right(self):
        r = tc.compare_poses(self.A, self.B)
        self.assertIn('does not say which pose is right', r['basis'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
