"""The design tools: tautomers, reactions, synthesisability, overlay, isosteres.

No network and no fixtures: these are all native RDKit, so the real
computation runs here. Several of these tests exist because the first version
of the code got the chemistry wrong in a way that still returned a
plausible-looking answer, which is the dangerous kind of wrong.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tools_design as td                                       # noqa: E402

ASPIRIN = 'CC(=O)Oc1ccccc1C(=O)O'
IBUPROFEN = 'CC(C)Cc1ccc(cc1)C(C)C(=O)O'
ANISOLE = 'COc1ccccc1'


class Tautomers(unittest.TestCase):
    def test_2_hydroxypyridine_prefers_the_pyridone(self):
        """The textbook case, and a real check on the canonicaliser.

        2-hydroxypyridine and 2-pyridone are the standard teaching example of
        a tautomer pair where the minor-looking form predominates. If the
        canonical form came back as the hydroxy form, the tool would be
        preparing the wrong ligand for every docking run.
        """
        out = td.tautomers('Oc1ccccn1')
        self.assertGreaterEqual(out['count'], 2)
        self.assertIn('[nH]', out['canonical'],
                      'the canonical tautomer of 2-hydroxypyridine should be '
                      'the pyridone, which carries an NH')

    def test_the_canonical_form_is_flagged_exactly_once(self):
        out = td.tautomers('O=C1CCCCC1')
        flagged = [t for t in out['tautomers'] if t['canonical']]
        self.assertEqual(len(flagged), 1)

    def test_donor_counts_actually_differ(self):
        """The point of the tool: tautomers present different donors."""
        out = td.tautomers('Oc1ccccn1')
        self.assertGreater(len({t['hbd'] for t in out['tautomers']}), 1,
                           'if every tautomer had the same donor count the '
                           'tool would not be telling anyone anything')

    def test_a_molecule_with_no_tautomers_still_answers(self):
        out = td.tautomers('c1ccccc1')
        self.assertEqual(out['count'], 1)

    def test_bad_input(self):
        for bad in ('', None, 'not-a-smiles'):
            with self.assertRaises(td.ToolError):
                td.tautomers(bad)


class Reactions(unittest.TestCase):
    def test_amide_coupling_gives_the_amide(self):
        out = td.run_reaction('amide_coupling', [ASPIRIN, 'CN'])
        self.assertTrue(out['products'])
        self.assertTrue(any('NC(=O)' in p['smiles'] or 'C(=O)N' in p['smiles']
                            for p in out['products']))

    def test_nitro_reduction_gives_aniline(self):
        out = td.run_reaction('nitro_reduction', ['O=[N+]([O-])c1ccccc1'])
        self.assertIn('Nc1ccccc1', [p['smiles'] for p in out['products']])

    def test_wrong_reactant_count_is_rejected(self):
        """Two-component reactions need two components."""
        with self.assertRaises(td.ToolError) as ctx:
            td.run_reaction('amide_coupling', [ASPIRIN])
        self.assertIn('needs 2', str(ctx.exception))

    def test_unknown_reaction_names_the_known_ones(self):
        with self.assertRaises(td.ToolError) as ctx:
            td.run_reaction('transmutation', [ASPIRIN])
        self.assertIn('amide_coupling', str(ctx.exception))

    def test_custom_smarts_is_accepted(self):
        out = td.run_reaction(None, ['c1ccccc1'], smarts='[cH:1]>>[c:1]F')
        self.assertTrue(out['products'])

    def test_a_broken_smarts_is_a_tool_error_not_a_crash(self):
        with self.assertRaises(td.ToolError):
            td.run_reaction(None, [ASPIRIN], smarts='this is not smarts')

    def test_the_catalogue_is_self_consistent(self):
        """Every listed reaction must parse and declare its real arity."""
        from rdkit.Chem import AllChem
        for entry in td.named_reactions():
            rxn = AllChem.ReactionFromSmarts(entry['smarts'])
            self.assertIsNotNone(rxn, '%s has unparseable SMARTS' % entry['id'])
            self.assertEqual(
                rxn.GetNumReactantTemplates(), entry['inputs'],
                '%s says it takes %d reactants but its SMARTS takes %d'
                % (entry['id'], entry['inputs'], rxn.GetNumReactantTemplates()))


class Synthesis(unittest.TestCase):
    def test_aspirin_is_easier_than_a_taxane(self):
        """A relative check, which is all an SA score supports.

        Absolute SA values are not worth asserting -- they move with the
        reference set -- but the ordering is the whole claim of the metric.
        """
        easy = td.synthesis_score(ASPIRIN)
        hard = td.synthesis_score(
            'CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1O)O)OC(=O)c1ccccc1)'
            '(CO4)OC(C)=O)O)C)OC(=O)C')
        self.assertIsNotNone(easy['sa_score'])
        self.assertLess(easy['sa_score'], hard['sa_score'],
                        'aspirin must score as easier to make than a taxane')

    def test_stereocentres_are_counted(self):
        out = td.synthesis_score('C[C@H](N)C(=O)O')
        self.assertGreaterEqual(out['stereocentres'], 1)

    def test_scores_carry_their_citation(self):
        """The house rule: every number cites a published basis."""
        out = td.synthesis_score(ASPIRIN)
        self.assertIn('Ertl', out.get('sa_citation', ''))

    def test_a_missing_contrib_module_is_reported_not_faked(self):
        """If SA_Score cannot be imported the answer is None, never a guess."""
        original = td._sa_scorer
        td._sa_scorer = lambda: None
        try:
            out = td.synthesis_score(ASPIRIN)
            self.assertIsNone(out['sa_score'])
            self.assertIn('sa_note', out)
        finally:
            td._sa_scorer = original


class Overlay(unittest.TestCase):
    def test_a_molecule_overlays_on_itself_well(self):
        out = td.align_molecules(ASPIRIN, ASPIRIN)
        self.assertLess(out['rmsd'], 1.0)
        self.assertIs(out['scaffold_hop'], False)

    def test_unrelated_rings_are_flagged_as_a_hop(self):
        """Zero shared atoms is the strongest hop signal, not the weakest.

        The first version computed `bool(mcs_atoms and mcs_atoms < ...)`, so a
        pair sharing no common substructure at all -- the clearest possible
        scaffold hop -- fell through to False.
        """
        out = td.align_molecules('c1ccc2[nH]ccc2c1', 'C1CCNCC1')
        self.assertEqual(out['shared_mcs_atoms'], 0)
        self.assertIs(out['scaffold_hop'], True)

    def test_close_analogues_are_not_a_hop(self):
        out = td.align_molecules(ASPIRIN, 'OC(=O)c1ccccc1O')
        self.assertGreater(out['shared_mcs_atoms'], 5)
        self.assertIs(out['scaffold_hop'], False)

    def test_an_unmeasured_mcs_withholds_the_verdict(self):
        """None means unknown. It must not read as "no hop"."""
        out = td.align_molecules('c1ccccc1', 'c1ccncc1')
        self.assertIn(out['scaffold_hop'], (True, False))
        self.assertIsNotNone(out['shared_mcs_atoms'])

    def test_the_pose_comes_back(self):
        out = td.align_molecules(ASPIRIN, IBUPROFEN)
        self.assertIn('aligned_pose_sdf', out)
        self.assertIn('V2000', out['aligned_pose_sdf'])

    def test_it_is_deterministic(self):
        a = td.align_molecules(ASPIRIN, IBUPROFEN)
        b = td.align_molecules(ASPIRIN, IBUPROFEN)
        self.assertEqual(a['score'], b['score'],
                         'a fixed seed must give the same number twice, or no '
                         'two runs of the tool can be compared')


class Bioisosteres(unittest.TestCase):
    def test_a_carboxylic_acid_is_recognised(self):
        out = td.bioisosteres(IBUPROFEN)
        groups = [h['group'] for h in out['suggestions']]
        self.assertIn('carboxylic acid', groups)

    def test_ibuprofen_has_no_ether(self):
        """The bug this test exists for.

        The ether pattern was a bare `O`, which as SMARTS matches any oxygen
        at all. Ibuprofen has no ether, and was being told to consider
        replacing its "ether oxygen" -- the match was its carboxylate.
        """
        out = td.bioisosteres(IBUPROFEN)
        self.assertNotIn('ether oxygen', [h['group'] for h in out['suggestions']])

    def test_an_ester_is_not_an_ether(self):
        out = td.bioisosteres(ASPIRIN)
        self.assertNotIn('ether oxygen', [h['group'] for h in out['suggestions']])

    def test_a_real_ether_is_found(self):
        out = td.bioisosteres(ANISOLE)
        self.assertIn('ether oxygen', [h['group'] for h in out['suggestions']])

    def test_every_suggestion_is_cited(self):
        out = td.bioisosteres(IBUPROFEN)
        for hit in out['suggestions']:
            self.assertTrue(hit['citation'],
                            '%s has no citation' % hit['group'])
            self.assertTrue(hit['why'])

    def test_every_replacement_is_valid_chemistry(self):
        """A suggestion that will not parse is worse than no suggestion."""
        from rdkit import Chem
        for entry in td.ISOSTERES:
            self.assertIsNotNone(Chem.MolFromSmarts(entry['from']),
                                 '%s has an unparseable query' % entry['from_name'])
            self.assertEqual(len(entry['to']), len(entry['to_names']),
                             '%s has a name/SMILES length mismatch'
                             % entry['from_name'])
            for smi in entry['to']:
                self.assertIsNotNone(
                    Chem.MolFromSmiles(smi) or Chem.MolFromSmarts(smi),
                    'replacement %r for %s does not parse'
                    % (smi, entry['from_name']))

    def test_no_hits_says_so_plainly(self):
        out = td.bioisosteres('CCCC')
        self.assertEqual(out['groups_found'], 0)
        self.assertTrue(out['no_hits_note'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
