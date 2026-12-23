"""Consensus docking: two engines, identical inputs, an honest verdict.

The launch brief names this as the differentiator to pitch, which is exactly
why it needs tests that refuse to let it overclaim. Running two programs and
printing "they agree" is easy; the hard part is that agreement between a tool
and its own fork is weak evidence, and the payload has to say so.

No Vina and no smina are needed here: the pose comparison, the score parser
and the verdict bands are all pure functions over text and geometry.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rdkit import Chem                                     # noqa: E402
from rdkit.Chem import AllChem                             # noqa: E402

import docking                                             # noqa: E402


def _pose(smiles='CC(=O)Oc1ccccc1C(=O)O', shift=0.0, seed=42):
    """One embedded conformer as a molblock, optionally translated."""
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    m = Chem.RemoveHs(m)
    if shift:
        c = m.GetConformer()
        for i in range(m.GetNumAtoms()):
            p = c.GetAtomPosition(i)
            c.SetAtomPosition(i, (p.x + shift, p.y, p.z))
    return Chem.MolToMolBlock(m)


class PoseDistance(unittest.TestCase):
    """The measurement the whole feature rests on."""

    def test_a_pose_against_itself_is_zero(self):
        sdf = _pose()
        self.assertEqual(docking._pose_rmsd(sdf, sdf), 0.0)

    def test_it_measures_where_the_poses_sit(self):
        """CalcRMS, never GetBestRMS.

        GetBestRMS superposes the molecules before measuring, which answers
        "are these the same shape" when the question is "are these in the same
        place in the pocket". Two poses at opposite ends of a site would come
        back as a perfect match. A copy translated 5 A must read as 5 A.
        """
        a = _pose()
        b = _pose(shift=5.0)
        self.assertAlmostEqual(docking._pose_rmsd(a, b), 5.0, places=2)

    def test_an_unreadable_pose_is_not_agreement(self):
        """None, never 0.0: a parse failure must not read as a perfect match."""
        self.assertIsNone(docking._pose_rmsd('not a molblock', _pose()))
        self.assertIsNone(docking._pose_rmsd('', ''))

    def test_two_different_molecules_are_refused(self):
        """Comparing unlike atom counts would produce a meaningless number."""
        self.assertIsNone(docking._pose_rmsd(_pose(), _pose('c1ccccc1')))


class Verdicts(unittest.TestCase):
    def test_the_bands_are_the_redocking_bands(self):
        """One number should mean one thing across this codebase."""
        self.assertEqual(docking.CONSENSUS_AGREE_A, 2.0)
        self.assertEqual(docking.CONSENSUS_MARGINAL_A, 3.0)

    def test_each_band_lands_where_it_should(self):
        cases = [(0.0, 'agree'), (1.9, 'agree'), (2.0, 'agree'),
                 (2.01, 'partial'), (3.0, 'partial'),
                 (3.01, 'disagree'), (12.0, 'disagree'),
                 (None, 'not measured')]
        for rmsd, expected in cases:
            self.assertEqual(docking._consensus_verdict(rmsd)[0], expected,
                             'rmsd %r should be %s' % (rmsd, expected))

    def test_agreement_does_not_claim_correctness(self):
        """The one sentence this feature must never get wrong."""
        _, why = docking._consensus_verdict(0.5)
        self.assertIn('does not mean the pose is right', why)

    def test_disagreement_says_the_run_is_unresolved(self):
        _, why = docking._consensus_verdict(8.0)
        self.assertIn('unresolved', why)
        self.assertIn('wrong', why)

    def test_an_unmeasured_comparison_says_nothing_either_way(self):
        verdict, why = docking._consensus_verdict(None)
        self.assertEqual(verdict, 'not measured')
        self.assertIn('either way', why)


class SminaOutput(unittest.TestCase):
    MODEL = ('MODEL %d\n%s'
             'ATOM      1  C   UNL     1      %6.3f   2.000   3.000  0.00  0.00'
             '     0.000 C\nENDMDL\n')

    def _text(self, entries):
        out = ''
        for i, (remark, x) in enumerate(entries, start=1):
            out += self.MODEL % (i, remark, x)
        return out

    def test_it_reads_sminas_own_remark(self):
        text = self._text([('REMARK minimizedAffinity -7.43\n', 1.0),
                           ('REMARK minimizedAffinity -6.10\n', 1.5)])
        poses = docking._parse_smina_poses(text)
        self.assertEqual([p['affinity'] for p in poses], [-7.43, -6.10])

    def test_it_also_reads_the_vina_remark(self):
        """Some smina builds emit the Vina form instead."""
        text = self._text([('REMARK VINA RESULT:   -8.20   0.000   0.000\n', 1.0)])
        self.assertEqual(docking._parse_smina_poses(text)[0]['affinity'], -8.20)

    def test_an_unscored_model_is_skipped_not_defaulted(self):
        """A zero affinity would sort to the top and look like a perfect hit."""
        text = self._text([('REMARK minimizedAffinity -7.00\n', 1.0),
                           ('', 2.0)])
        poses = docking._parse_smina_poses(text)
        self.assertEqual(len(poses), 1)
        self.assertEqual(poses[0]['affinity'], -7.00)

    def test_no_scored_models_is_an_empty_list(self):
        self.assertEqual(docking._parse_smina_poses(self._text([('', 1.0)])), [])


class TheSecondOpinionIsActuallySecond(unittest.TestCase):
    """The flaw that nearly shipped.

    smina's default scoring function is Vina's own. Run that way, a
    "consensus" compares two implementations of one function: the first live
    run put the top poses 0.031 A apart with a score gap of 0.00 kcal/mol,
    which reads as a resounding agreement and is very nearly a tautology.
    """

    def test_the_default_scoring_function_is_not_vinas(self):
        self.assertEqual(docking.SMINA_SCORING, 'vinardo')

    def test_the_scoring_function_is_passed_to_smina(self):
        import inspect
        src = inspect.getsource(docking._run_smina)
        self.assertIn("'--scoring'", src)

    def test_a_same_function_run_is_labelled_as_such(self):
        """Falling back must never be silent."""
        import inspect
        src = inspect.getsource(docking._run_job)
        self.assertIn('independent', src)
        self.assertIn("not as a second", src)

    def test_scores_are_not_subtracted_across_scoring_functions(self):
        """Vina kcal/mol and Vinardo kcal/mol are different scales."""
        import inspect
        src = inspect.getsource(docking._run_job)
        self.assertIn('None if independent else', src)


class Availability(unittest.TestCase):
    def test_consensus_needs_both_engines(self):
        self.assertEqual(
            docking.CONSENSUS_AVAILABLE,
            bool(docking.DOCKING_AVAILABLE and docking.SMINA_VERSION))

    def test_the_engines_payload_says_what_is_missing(self):
        e = docking.engines()
        for key in ('vina', 'smina', 'consensus'):
            self.assertIn(key, e)
            self.assertIn('available', e[key])
        if not e['consensus']['available']:
            self.assertTrue(e['consensus']['message'],
                            'an unavailable consensus must say why')

    def test_smina_is_cited(self):
        """Every engine that produces a number on this site carries a citation."""
        self.assertIn('Koes', docking.engines()['smina']['citation'])

    def test_a_consensus_is_refused_rather_than_faked(self):
        """Docking once and calling it a consensus is the failure to avoid."""
        if docking.CONSENSUS_AVAILABLE:
            self.skipTest('smina is installed here, so there is nothing to refuse')
        if not docking.DOCKING_AVAILABLE:
            self.skipTest('no docking engine on this host at all')
        with self.assertRaises(docking.DockingError) as cm:
            docking.submit({'receptor_pdb': 'x' * 200, 'ligand_smiles': 'CCO',
                            'center': [0, 0, 0], 'size': [20, 20, 20]},
                           consensus=True)
        self.assertIn('smina', str(cm.exception))


class Screening(unittest.TestCase):
    """Virtual screening (Phase 7.11): a list of ligands into one site."""

    BASE = {'receptor_pdb': 'x' * 200, 'center': [0, 0, 0], 'size': [20, 20, 20]}

    def _submit(self, **kw):
        params = dict(self.BASE)
        params.update(kw.pop('params', {}))
        return docking.submit(params, **kw)

    def test_the_plans_ligand_cap_is_enforced(self):
        """`ligands_per_batch` is what the pricing page already sells."""
        with self.assertRaises(docking.DockingError) as cm:
            self._submit(params={'ligands': ['CCO', 'CCC']}, max_ligands=1)
        self.assertIn('1 ligand in one screen', str(cm.exception))

    def test_a_list_is_required_to_be_a_list(self):
        with self.assertRaises(docking.DockingError):
            self._submit(params={'ligands': 'CCO'}, max_ligands=10)

    def test_an_empty_set_is_refused(self):
        for empty in ([], ['', '   ']):
            with self.assertRaises(docking.DockingError):
                self._submit(params={'ligands': empty}, max_ligands=10)

    def test_a_screen_charges_per_ligand(self):
        """Twenty docks are twenty docks however they were submitted.

        Charging a screen as one job would make it the way round the docking
        allowance, which is the limit that protects the one paid-for machine.
        """
        import inspect
        src = inspect.getsource(sys.modules['docking'])
        self.assertIn('ligands', src)
        # The weighting itself lives in the routes, which know the plan.
        app_src = open(os.path.join(ROOT, 'app.py'), encoding='utf-8').read()
        self.assertIn('n_lig = len(data.get(\'ligands\') or []) or 1', app_src)
        self.assertIn('* n_lig', app_src)

    def test_a_screen_ranks_on_efficiency_as_well_as_score(self):
        """Ranking on affinity alone finds the biggest molecule in the set."""
        import inspect
        src = inspect.getsource(docking._run_screen)
        self.assertIn('ligand_efficiency', src)
        self.assertIn('heavy', src)

    def test_a_failed_ligand_does_not_kill_the_screen(self):
        import inspect
        src = inspect.getsource(docking._run_screen)
        self.assertIn('failures.append', src)
        self.assertIn('No ligand in this set could be docked', src)

    def test_it_does_not_claim_to_predict_activity(self):
        import inspect
        src = inspect.getsource(docking._run_screen)
        self.assertIn('not a prediction of activity', src)


if __name__ == '__main__':
    unittest.main(verbosity=2)
