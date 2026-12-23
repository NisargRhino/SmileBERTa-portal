"""The fpocket wrapper: parsing, geometry and honest unavailability.

The binary is not installed on a developer machine and cannot be built on
Apple Silicon -- upstream ships prebuilt molfile plugins for LINUXAMD64 and
MACOSXX86_64 only -- so these tests exercise the parts that are this
repository's own: the output parser, the centroid and box derived from a
pocket's atoms, and the refusal to pretend the tool exists when it does not.

The fixture is a verbatim excerpt of fpocket's own reference output for 1UYD,
taken from `tests/reference_output/1UYD_out/1UYD_info.txt` in the upstream
source tree. It is inlined rather than downloaded so the test needs no
network and no checkout of fpocket.

Two parser bugs were found by checking against that real output rather than
against what the format was assumed to be:

  * `'volume' in key` also matches "Volume score", which is a different field
    on a different scale. Pocket 1's volume was being reported as 3.9 cubic
    angstroms when the true figure is 1455.5.
  * `'polar' in key` also matches "Apolar alpha sphere proportion", so the
    polar and apolar figures collided and the apolar one was never recorded.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tools_pocket as tp                                       # noqa: E402

# Verbatim from fpocket's reference output for 1UYD.
INFO_FIXTURE = """Pocket 1 :
\tScore : \t0.664
\tDruggability Score : \t0.855
\tNumber of Alpha Spheres : \t143
\tTotal SASA : \t214.924
\tPolar SASA : \t111.068
\tApolar SASA : \t103.856
\tVolume : \t1455.507
\tMean local hydrophobic density : \t53.083
\tMean alpha sphere radius :\t3.977
\tMean alp. sph. solvent access : \t0.451
\tApolar alpha sphere proportion : \t0.503
\tHydrophobicity score:\t39.727
\tVolume score: \t 3.939
\tPolarity score:\t 13
\tCharge score :\t -2
\tProportion of polar atoms: \t36.905
\tAlpha sphere density : \t7.258
\tCent. of mass - Alpha Sphere max dist: \t15.280
\tFlexibility : \t0.000

Pocket 2 :
\tScore : \t0.122
\tDruggability Score : \t0.001
\tNumber of Alpha Spheres : \t24
\tTotal SASA : \t64.728
\tVolume : \t301.904
\tMean alpha sphere radius :\t4.013
\tApolar alpha sphere proportion : \t0.208
\tHydrophobicity score:\t-15.733
\tVolume score: \t 3.667
\tProportion of polar atoms: \t52.174
\tFlexibility : \t0.110
"""

# Four atoms forming a known box, so the centroid is checkable by hand.
ATOMS_FIXTURE = """ATOM      1  N   LEU A  10       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  LEU A  10       2.000   0.000   0.000  1.00 20.00           C
ATOM      3  N   VAL A  11       0.000   4.000   0.000  1.00 20.00           N
ATOM      4  CA  VAL A  11       2.000   4.000   6.000  1.00 20.00           C
"""


class Parsing(unittest.TestCase):
    def setUp(self):
        self.pockets = tp._parse_info(INFO_FIXTURE)

    def test_both_pockets_are_found(self):
        self.assertEqual([p['rank'] for p in self.pockets], [1, 2])

    def test_the_real_volume_is_read_not_the_volume_score(self):
        """The first bug. 1455.507, not the 3.939 of "Volume score"."""
        self.assertEqual(self.pockets[0]['volume_a3'], 1455.5)
        self.assertEqual(self.pockets[0]['volume_score'], 3.939)

    def test_polar_and_apolar_do_not_collide(self):
        """The second bug: "Apolar ... proportion" also contains "polar"."""
        p = self.pockets[0]
        self.assertEqual(p['apolar_sphere_fraction'], 0.503)
        self.assertEqual(p['polar_atom_fraction'], 36.905)

    def test_the_headline_numbers(self):
        p = self.pockets[0]
        self.assertEqual(p['score'], 0.664)
        self.assertEqual(p['druggability'], 0.855)
        self.assertEqual(p['alpha_spheres'], 143)
        self.assertEqual(p['sasa_a2'], 214.9)
        self.assertEqual(p['hydrophobicity_score'], 39.73)

    def test_a_zero_is_kept_as_a_zero(self):
        """Flexibility 0.000 is a measurement, not a missing value."""
        self.assertEqual(self.pockets[0]['flexibility'], 0.0)
        self.assertIn('flexibility', self.pockets[0])

    def test_junk_lines_are_ignored(self):
        pockets = tp._parse_info('not a pocket\nScore : 1.0\n' + INFO_FIXTURE)
        self.assertEqual(len(pockets), 2)

    def test_empty_input(self):
        self.assertEqual(tp._parse_info(''), [])


class Geometry(unittest.TestCase):
    def setUp(self):
        self.geom = tp._centre_and_residues(ATOMS_FIXTURE)

    def test_the_centroid_is_the_mean_of_the_atoms(self):
        self.assertEqual(self.geom['center'], {'x': 1.0, 'y': 2.0, 'z': 1.5})

    def test_the_box_covers_the_pocket_with_margin(self):
        """Span plus 8 angstroms, floored at 16 so a small pocket is dockable."""
        box = self.geom['suggested_box']
        self.assertEqual(box['size_z'], 16.0)       # span 6 + 8 = 14, floored
        self.assertEqual(box['size_x'], 16.0)       # span 2 + 8 = 10, floored
        self.assertGreaterEqual(box['size_y'], 16.0)

    def test_residues_are_deduplicated_by_chain_and_number(self):
        self.assertEqual(self.geom['residue_count'], 2)
        self.assertEqual([r['residue'] for r in self.geom['lining_residues']],
                         ['LEU', 'VAL'])
        self.assertEqual(self.geom['lining_residues'][0]['number'], 10)

    def test_atoms_are_counted(self):
        self.assertEqual(self.geom['atom_count'], 4)

    def test_a_body_with_no_atoms_returns_nothing(self):
        self.assertEqual(tp._centre_and_residues('REMARK nothing here'), {})


class Unavailable(unittest.TestCase):
    """Absent binary: say so, never substitute the rejected method.

    `tools_chem.find_pockets` is still in the tree and still importable. It
    was measured at 6 to 11 angstrom from the true site on 3PTB and 1M17,
    which is too far to place a docking box. Falling back to it would hand the
    caller a wrong answer under fpocket's name, which is worse than no answer.
    """

    def test_status_reports_absence_plainly(self):
        original = tp.FPOCKET_BIN
        tp.FPOCKET_BIN = None
        try:
            status = tp.status()
            self.assertFalse(status['available'])
            self.assertIn('not installed', status['message'])
        finally:
            tp.FPOCKET_BIN = original

    def test_find_pockets_refuses_rather_than_falling_back(self):
        original = tp.FPOCKET_BIN
        tp.FPOCKET_BIN = None
        try:
            with self.assertRaises(tp.ToolError) as ctx:
                tp.find_pockets(ATOMS_FIXTURE)
            self.assertIn('fpocket', str(ctx.exception))
        finally:
            tp.FPOCKET_BIN = original

    def test_status_always_carries_the_citation(self):
        self.assertIn('Le Guilloux', tp.status()['citation'])


class InputValidation(unittest.TestCase):
    """Validation must happen whether or not the binary is present."""

    def setUp(self):
        self.original = tp.FPOCKET_BIN
        # A path that exists so availability passes; nothing is executed
        # because validation rejects the input first.
        tp.FPOCKET_BIN = '/bin/echo'

    def tearDown(self):
        tp.FPOCKET_BIN = self.original

    def test_empty_structure(self):
        with self.assertRaises(tp.ToolError):
            tp.find_pockets('')

    def test_something_that_is_not_a_pdb(self):
        with self.assertRaises(tp.ToolError) as ctx:
            tp.find_pockets('SMILES: CCO\njust some text')
        self.assertIn('ATOM', str(ctx.exception))

    def test_an_oversized_structure_is_refused(self):
        big = 'ATOM  ' + ('x' * (tp.MAX_PDB_BYTES + 10))
        with self.assertRaises(tp.ToolError) as ctx:
            tp.find_pockets(big)
        self.assertIn('larger than', str(ctx.exception))


if __name__ == '__main__':
    unittest.main(verbosity=2)
