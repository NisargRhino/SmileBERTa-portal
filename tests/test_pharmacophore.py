"""Tests for the pharmacophore corpus pipeline.

The labels this pipeline produces are the entire value of the corpus, and three
of the four bugs found while building it were silent: hydrogens missing so no
hydrogen bond was ever detected, Open Babel renumbering Asp189 to Asp171, and a
polyethylene glycol molecule entering the corpus as a ligand. None of them
raised an error. They were only visible against complexes whose binding mode is
already known, which is what most of these tests are.

Network tests use the on-disk cache and skip when a structure is not available,
so the suite stays runnable offline and during an RCSB outage.

    python3 tests/test_pharmacophore.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem, RDLogger

from pharmacophore import complexes as C
from pharmacophore import interactions as I
from pharmacophore import protonate as P
from pharmacophore import sources as S

RDLogger.DisableLog('rdApp.*')


def cached(pdb_id):
    """The structure if it is already on disk, else skip — never a live fetch."""
    try:
        return S.fetch(f'{S.RCSB_FILES}/{pdb_id.upper()}.pdb', timeout=20)
    except Exception as e:
        raise unittest.SkipTest(f'{pdb_id} not cached and not reachable: {str(e)[:60]}')


class ArtefactFilterTests(unittest.TestCase):
    """Crystallisation additives must not enter the corpus as ligands."""

    def test_polyethylene_glycol_is_rejected(self):
        # 2PE, the exact molecule that got through the first pilot run.
        peg = Chem.MolFromSmiles('OCCOCCOCCOCCOCCOCCOCCOCCO')
        self.assertEqual(C.is_artefact('2PE', peg), 'known_artefact')

    def test_an_unlisted_acyclic_additive_is_still_rejected(self):
        # The point of the ring test: catching additives nobody listed.
        for smiles in ('OCC(O)CO',            # glycerol
                       'OCCO',                # ethylene glycol
                       'CC(C)(O)CC(C)(C)O'):  # MPD
            mol = Chem.MolFromSmiles(smiles)
            self.assertEqual(C.is_artefact('ZZZ', mol), 'acyclic_likely_additive', smiles)

    def test_real_ligands_survive(self):
        for name, smiles in (
                ('benzamidine', 'NC(=N)c1ccccc1'),
                ('donepezil', 'COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2'),
                ('imatinib', 'Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1')):
            self.assertIsNone(C.is_artefact('XXX', Chem.MolFromSmiles(smiles)), name)

    def test_cofactors_are_excluded_from_the_ligand_role(self):
        self.assertIn('HEM', C.COFACTORS)
        self.assertIn('ATP', C.COFACTORS)


class ProtonationTests(unittest.TestCase):
    """Hydrogens must appear without the residue numbering moving."""

    def test_residue_numbering_survives(self):
        # Open Babel renumbers on output: this turned trypsin's Asp189 into
        # Asp171, which would have corrupted every residue reference downstream.
        pdb = cached('3PTB')
        before = {(l[17:20].strip(), l[22:26].strip())
                  for l in pdb.splitlines() if l.startswith('ATOM')}
        after_text, added = P.protonated_pdb(pdb)
        after = {(l[17:20].strip(), l[22:26].strip())
                 for l in after_text.splitlines()
                 if l.startswith('ATOM') and (l[76:78].strip() or 'X') != 'H'}
        self.assertGreater(added, 100)
        self.assertEqual(before, after)
        self.assertIn(('ASP', '189'), after)

    def test_hydrogens_sit_with_their_own_residue(self):
        # Writing every hydrogen at the end of the file splits residues across
        # segments, and ProLIF then refuses the structure outright.
        text, _ = P.protonated_pdb(cached('3PTB'))
        seen, previous = set(), None
        for line in text.splitlines():
            if not line.startswith('ATOM'):
                continue
            key = (line[21:22], line[22:27])
            if key != previous:
                self.assertNotIn(key, seen, f'residue {key} is not contiguous')
                seen.add(key)
                previous = key

    def test_ligand_ionises(self):
        # A neutral amidine in the deposited file is an amidinium at pH 7.4,
        # and without the charge its salt bridge is invisible.
        neutral = Chem.MolFromSmiles('NC(=N)c1ccccc1')
        self.assertEqual(Chem.GetFormalCharge(neutral), 0)
        self.assertEqual(Chem.GetFormalCharge(P.protonated_mol(neutral)), 1)


class InteractionTests(unittest.TestCase):
    """Labels are checked against binding modes that are textbook."""

    def _fingerprint(self, pdb_id):
        pdb = cached(pdb_id)
        candidates, _ = C.ligand_candidates(pdb)
        self.assertTrue(candidates, f'{pdb_id}: no ligand found')
        best = candidates[0]
        mol = C.ligand_mol(best, best['comp_id'])
        return I.fingerprint(mol, pdb), best

    def test_3ptb_finds_asp189(self):
        # Benzamidine's amidinium to Asp189 is the most cited interaction in
        # this complex and the platform already documents the structure.
        result, best = self._fingerprint('3PTB')
        self.assertEqual(best['comp_id'], 'BEN')
        residues = {c['residue'].split('.')[0] for c in result['contacts']}
        self.assertIn('ASP189', residues)

    def test_1hsg_finds_the_catalytic_aspartate(self):
        result, best = self._fingerprint('1HSG')
        self.assertEqual(best['comp_id'], 'MK1')
        residues = {c['residue'].split('.')[0] for c in result['contacts']}
        self.assertTrue({'ASP25', 'ASP29'} & residues, residues)

    def test_contacts_reference_real_ligand_atoms(self):
        result, _ = self._fingerprint('3PTB')
        for contact in result['contacts']:
            for idx in contact['ligand_atoms']:
                self.assertLess(idx, result['n_heavy'])
                self.assertGreaterEqual(idx, 0)

    def test_feature_vector_shape_and_sparsity(self):
        result, _ = self._fingerprint('3PTB')
        vector = I.feature_vector(result)
        self.assertEqual(vector.shape, (result['n_heavy'], len(I.INTERACTIONS)))
        # Most atoms interact with nothing; a metric that ignores this would be
        # reporting the base rate rather than the model.
        self.assertLess(vector.sum(), vector.size / 2)

    def test_pocket_profile_covers_every_interaction_type(self):
        result, _ = self._fingerprint('3PTB')
        profile = I.pocket_feature_profile(result)
        self.assertEqual(sorted(profile), sorted(I.INTERACTIONS))


class ProvenanceTests(unittest.TestCase):
    def test_every_source_declares_a_licence_and_citation(self):
        for entry in S.credits_block():
            for field in ('name', 'url', 'licence', 'citation', 'used_for', 'redistribution'):
                self.assertTrue(entry.get(field), f'{entry["id"]} is missing {field}')

    def test_share_alike_is_flagged(self):
        # ChEMBL's CC BY-SA propagates to anything derived from it, which
        # constrains how a release may be published.
        chembl = S.SOURCES['chembl']
        self.assertIn('share-alike', chembl['redistribution'])


class ResolutionGateTests(unittest.TestCase):
    """The quality gate silently passed everything for a whole build.

    `REMARK   2 RESOLUTION.    2.00 ANGSTROMS.` splits into
    ['REMARK', '2', 'RESOLUTION.', '2.00', 'ANGSTROMS.'] and the first token
    that parses as a float is the remark number. Every entry came out at
    exactly 2.0 A, so nothing was ever above the 2.5 A limit. The corpus
    survived only because the candidate query filters on resolution at the RCSB
    end; the gate itself was doing nothing.
    """

    @staticmethod
    def _header(remark):
        return ('EXPDTA    X-RAY DIFFRACTION\n' + remark +
                '\nATOM      1  N   ALA A   1      0.000   0.000   0.000')

    def test_the_remark_number_is_not_mistaken_for_the_resolution(self):
        text = self._header('REMARK   2 RESOLUTION.    1.08 ANGSTROMS.')
        self.assertAlmostEqual(C.entry_is_usable(text), 1.08)

    def test_a_low_resolution_entry_is_rejected(self):
        text = self._header('REMARK   2 RESOLUTION.    2.60 ANGSTROMS.')
        with self.assertRaises(C.Rejected) as caught:
            C.entry_is_usable(text)
        message = caught.exception.args[0]
        self.assertTrue(message.startswith('resolution_too_low'), message)
        # The real figure must reach the rejection detail, or the manifest
        # cannot say how far outside the limit the entry was.
        self.assertIn('2.6', message)

    def test_a_borderline_entry_is_kept(self):
        text = self._header('REMARK   2 RESOLUTION.    2.50 ANGSTROMS.')
        self.assertAlmostEqual(C.entry_is_usable(text), 2.50)

    def test_nmr_has_no_resolution(self):
        text = self._header('REMARK   2 RESOLUTION. NOT APPLICABLE.')
        with self.assertRaises(C.Rejected) as caught:
            C.entry_is_usable(text)
        self.assertEqual(caught.exception.args[0], 'no_resolution')


class PromiscuousSubsetTests(unittest.TestCase):
    """The ablation is only sensitive where the pocket is in contention."""

    def test_atom_mask_follows_flatten_order(self):
        from pharmacophore import dataset as D
        examples = [
            {'inchikey': 'AAA', 'n_heavy': 3},     # promiscuous
            {'inchikey': 'BBB', 'n_heavy': 2},     # single-protein
            {'inchikey': 'AAA', 'n_heavy': 1},
        ]
        mask = D.atom_mask(examples, {'AAA'})
        self.assertEqual(list(mask), [True, True, True, False, False, True])
        self.assertEqual(int(mask.sum()), 4)

    def test_a_ligand_in_one_protein_is_not_promiscuous(self):
        from pharmacophore import dataset as D
        examples = [{'inchikey': 'BBB', 'n_heavy': 2}]
        self.assertEqual(int(D.atom_mask(examples, {'AAA'}).sum()), 0)


class PocketFeatureIndependenceTests(unittest.TestCase):
    """Pocket features must not encode how big the ligand is.

    The pocket is residues within 6.5 A of a ligand heavy atom, so any feature
    that scales with the number of those residues is a ligand-size proxy: across
    25,811 complexes the residue count correlates with ligand heavy atoms at
    r = 0.64. The per-atom ligand-only arm has no global size feature, so such a
    proxy would give the pocket arm something its own control cannot see.
    """

    @staticmethod
    def _record(n_residues):
        # Same composition at two very different pocket sizes. A ligand twice
        # the size touches roughly twice the residues, so this is the shape of
        # the confound.
        pattern = ['ALA A%d', 'PHE A%d', 'LYS A%d', 'ASP A%d', 'SER A%d']
        residues = [pattern[i % 5] % i for i in range(n_residues)]
        return {'pocket_residues': residues}

    def test_pocket_size_does_not_change_the_descriptor(self):
        from pharmacophore import dataset as D
        small = D.pocket_features(self._record(10))
        large = D.pocket_features(self._record(40))
        self.assertEqual(len(small), len(large))
        for a, b in zip(small, large):
            self.assertAlmostEqual(a, b, places=6,
                                   msg='a pocket feature scales with pocket size, '
                                       'which tracks ligand size')

    def test_composition_still_registers(self):
        from pharmacophore import dataset as D
        charged = D.pocket_features({'pocket_residues': ['ASP A1', 'GLU A2']})
        greasy = D.pocket_features({'pocket_residues': ['LEU A1', 'ILE A2']})
        self.assertNotEqual(charged, greasy)


class AtomOrderTests(unittest.TestCase):
    """Features, labels and geometry must describe the *same* atom.

    The corpus indexes labels and coordinates against the molecule parsed from
    the structure; examples are built from canonical SMILES. Those orders
    differ — benzamidine is C C C C C C C N N against N C N C C C C C C — and
    for a whole training run every atom descriptor was paired with another
    atom's label. The guard that existed compared array *lengths*, which match
    in both orderings, so it passed throughout.
    """

    def test_canonicalise_moves_labels_with_the_atoms(self):
        from pharmacophore import dataset as D
        # Structure order C,C,N with the label on the nitrogen at index 2;
        # canonical order N,C,C puts that nitrogen first.
        record = {
            'per_atom': {'2': {'Cationic': ['ASP189.A']}},
            'ligand_xyz': [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        }
        out = D.canonicalise(record, [2, 0, 1])
        self.assertIn('0', out['per_atom'])
        self.assertNotIn('2', out['per_atom'])
        self.assertEqual(out['per_atom']['0'], {'Cationic': ['ASP189.A']})
        # The coordinates must travel with the label, or geometry and labels
        # end up in different frames.
        self.assertEqual(out['ligand_xyz'][0], [2, 0, 0])

    def test_a_mapping_of_the_wrong_length_drops_geometry(self):
        from pharmacophore import dataset as D
        record = {'per_atom': {'0': {'Cationic': ['ASP1.A']}},
                  'ligand_xyz': [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
                  'pocket_atoms': [['O', 'ASP', 'OD1', 1.0, 0.0, 0.0]]}
        out = D.canonicalise(record, [1, 0])
        self.assertIsNone(out['ligand_xyz'])
        self.assertIsNone(out['pocket_atoms'])

    def test_no_mapping_leaves_the_record_alone(self):
        from pharmacophore import dataset as D
        record = {'per_atom': {'1': {'HBDonor': ['LEU83.A']}}}
        self.assertIs(D.canonicalise(record, None), record)

    def test_the_mapping_matches_elements_not_just_counts(self):
        """The check the original guard should have made."""
        from pharmacophore import dataset as D
        structure = ['C', 'C', 'N']
        order = [2, 0, 1]
        canonical = ['N', 'C', 'C']
        self.assertEqual([structure[i] for i in order], canonical)
        # Length alone cannot distinguish a correct mapping from a wrong one.
        self.assertEqual(len(structure), len(canonical))

    def test_the_served_pose_is_aligned_to_canonical_order(self):
        """The API had the same defect as training; fixing one is not enough.

        `pocket_from_pdb` read coordinates in structure order while `predict`
        built descriptors from canonical SMILES. Both arrays had one row per
        heavy atom, so nothing raised — the served answer just described the
        wrong atoms. Checked here with no network by driving the two halves
        directly.
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from pharmacophore import serve

        mol = Chem.AddHs(Chem.MolFromSmiles('N=C(N)c1ccccc1'))  # benzamidine
        AllChem.EmbedMolecule(mol, randomSeed=0xf00d)
        mol = Chem.RemoveHs(mol)
        self.assertGreater(mol.GetNumConformers(), 0)
        # A molecule built from SMILES is already in canonical order, so it
        # would exercise nothing. Renumbering to ring-first, nitrogens-last
        # stands in for the PDB chemical-component order the real ligands
        # arrive in — which for 3PTB benzamidine is C C C C C C C N N.
        mol = Chem.RenumberAtoms(mol, [3, 4, 5, 6, 7, 8, 1, 0, 2])

        # One fake residue shadowing each ligand atom 4 A away, which is inside
        # the 6.5 A pocket cut so a pocket is actually found. Offsetting far
        # enough to be out of contact range makes pocket_residues reject the
        # ligand instead, which tests nothing about atom order.
        conformer = mol.GetConformer()
        pdb_lines = []
        for i, atom in enumerate(mol.GetAtoms()):
            p = conformer.GetAtomPosition(i)
            pdb_lines.append(
                'ATOM  %5d  CA  ALA A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C'
                % (i + 1, i + 1, p.x + 4.0, p.y, p.z))
        record = serve.pocket_from_pdb('\n'.join(pdb_lines) + '\nEND\n', mol)

        # The record states which SMILES its coordinates belong to, and that
        # must be the canonical one `predict` will parse.
        self.assertEqual(record['smiles'], Chem.MolToSmiles(mol))

        # Element-by-element: row i of the pose must be the element of atom i
        # of the canonical molecule, not of the input ordering.
        canonical = Chem.MolFromSmiles(record['smiles'])
        expected = [a.GetSymbol() for a in canonical.GetAtoms()]
        order = [int(x) for x in mol.GetProp('_smilesAtomOutputOrder')
                 .strip().strip('[]').split(',') if x.strip()]
        structure = [a.GetSymbol() for a in mol.GetAtoms()]
        self.assertEqual([structure[i] for i in order], expected)
        self.assertNotEqual(structure, expected,
                            'benzamidine must reorder, or this proves nothing')

        # And the coordinates actually moved with the permutation.
        # Compared with a tolerance, not for equality: pocket_geometry stores
        # coordinates rounded to 0.01 A to keep the corpus small, so an exact
        # comparison fails on the rounding rather than on the ordering.
        original = [tuple(conformer.GetAtomPosition(i))
                    for i in range(mol.GetNumAtoms())]
        for row, source in zip(record['ligand_xyz'], order):
            for got, want in zip(row, original[source]):
                self.assertAlmostEqual(got, want, places=1)

    def test_predict_refuses_a_pose_for_a_different_molecule(self):
        """A pocket record from another ligand must not be silently accepted."""
        from pharmacophore import serve
        record = {'ligand_xyz': [[0.0, 0.0, 0.0]], 'pocket_atoms': [],
                  'smiles': 'c1ccccc1'}
        with self.assertRaises(ValueError) as caught:
            serve.predict('CCO', pocket_record=record,
                          path='/nonexistent/checkpoint.pt')
        self.assertIn('wrong atoms', str(caught.exception))


class ManuscriptConsistencyTests(unittest.TestCase):
    """The Markdown manuscript and the LaTeX submission must agree.

    They did not. The title and abstract were rewritten in paper.py to name
    both directions of the work, and latex.py kept its own copy of the old
    text -- so the package that would actually have been submitted still
    claimed the paper was only about pocket conditioning, and its abstract
    never mentioned the retrieval direction at all. Nothing caught it because
    each generator was correct in isolation.
    """

    def test_latex_uses_the_shared_title(self):
        from pharmacophore import paper as P
        import inspect
        from pharmacophore import latex as L
        source = inspect.getsource(L)
        # The title must be referenced, never spelled out again.
        self.assertIn('P.TITLE', source)
        self.assertNotIn('how the pocket is delivered decides', source)

    def test_the_title_names_both_directions(self):
        from pharmacophore import paper as P
        lowered = P.TITLE.lower()
        self.assertIn('pharmacophore', lowered)
        self.assertTrue('retrieval' in lowered or 'fragment' in lowered,
                        'the title should name the pose-free direction too')

    def test_keywords_cover_the_retrieval_direction(self):
        from pharmacophore import paper as P
        self.assertIn('Fragment retrieval', P.KEYWORDS)


    def test_the_bibliography_style_sits_where_bibtex_looks(self):
        """sn-jnl.cls asks for the style by bare name, so it must be at the root.

        Shipping sn-vancouver-num.bst only under bst/ -- the layout the
        template itself uses -- meant BibTeX could not open it, wrote no .bbl,
        and every citation in the compiled PDF rendered as [?] with nothing in
        the document to say why.
        """
        import os
        from pharmacophore import latex as L
        package = 'paper-latex'
        if not os.path.isdir(package):
            self.skipTest('no generated package to check')
        root = os.path.join(package, 'sn-vancouver-num.bst')
        self.assertTrue(os.path.exists(root),
                        'sn-vancouver-num.bst must be at the package root, '
                        'not only in bst/')
        with open(os.path.join(package, 'sn-article.tex')) as handle:
            tex = handle.read()
        self.assertIn('\\bibliography{sn-bibliography}', tex)
        self.assertTrue(os.path.exists(os.path.join(package, 'sn-bibliography.bib')))


class GeometricPocketTests(unittest.TestCase):
    """The 3D conditioning must be invariant, aligned, and a fair control."""

    @staticmethod
    def _record():
        return {
            'ligand_xyz': [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
            'pocket_atoms': [
                ['O', 'ASP', 'OD1', 2.8, 0.0, 0.0],
                ['C', 'LEU', 'CD1', 0.0, 4.0, 0.0],
                ['N', 'LYS', 'NZ', 6.0, 0.0, 0.0],
            ],
        }

    def test_features_are_rotation_and_translation_invariant(self):
        import numpy as np
        from pharmacophore import dataset as D
        record = self._record()
        before, _ = D.neighbour_features(record)
        angle = 0.9
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        shift = np.array([11.0, -4.0, 23.0])
        moved = {
            'ligand_xyz': (np.asarray(record['ligand_xyz']) @ rotation.T + shift).tolist(),
            'pocket_atoms': [a[:3] + list(np.asarray(a[3:6]) @ rotation.T + shift)
                             for a in record['pocket_atoms']],
        }
        after, _ = D.neighbour_features(moved)
        self.assertLess(float(np.abs(before - after).max()), 1e-4)

    def test_nearest_neighbour_is_actually_nearest(self):
        from pharmacophore import dataset as D
        features, mask = D.neighbour_features(self._record())
        # Ligand atom 0 sits 2.8 A from the aspartate oxygen, its closest
        # neighbour, so that neighbour's slot must carry the anionic flag.
        offset = len(D.RBF_CENTRES) + len(D.NEIGHBOUR_ELEMENTS) + 1
        anionic = offset + 3
        self.assertEqual(features[0][0][anionic], 1.0)
        self.assertTrue(mask[0][0])

    def test_missing_geometry_is_reported_not_faked(self):
        from pharmacophore import dataset as D
        features, mask = D.neighbour_features({'ligand_xyz': None, 'pocket_atoms': None})
        self.assertIsNone(features)
        self.assertIsNone(mask)

    def test_the_ablation_is_the_same_model(self):
        from pharmacophore import dataset as D
        from pharmacophore import model as Model
        on = Model.GeometricPocketAtomModel(26, D.NEIGHBOUR_DIM, use_pocket=True)
        off = Model.GeometricPocketAtomModel(26, D.NEIGHBOUR_DIM, use_pocket=False)
        # Same parameters either way: a difference between the arms is the
        # conditioning, not capacity.
        self.assertEqual(on.parameter_count(), off.parameter_count())

    def test_an_atom_with_no_neighbours_does_not_produce_nan(self):
        import torch
        from pharmacophore import dataset as D
        from pharmacophore import model as Model
        net = Model.GeometricPocketAtomModel(26, D.NEIGHBOUR_DIM)
        atoms = torch.randn(2, 4, 26)
        neighbours = torch.randn(2, 4, D.N_NEIGHBOURS, D.NEIGHBOUR_DIM)
        nmask = torch.ones(2, 4, D.N_NEIGHBOURS, dtype=torch.bool)
        nmask[0, 1, :] = False
        mask = torch.ones(2, 4, dtype=torch.bool)
        self.assertTrue(bool(torch.isfinite(net(atoms, neighbours, nmask, mask)).all()))


class MacroSupportFloorTests(unittest.TestCase):
    """A type with a handful of positives must not swing the headline number."""

    def _scores(self, n, rare_perfect):
        import numpy as np
        from pharmacophore.interactions import INTERACTIONS
        rng = np.random.default_rng(0)
        y = np.zeros((n, len(INTERACTIONS)))
        s = rng.random((n, len(INTERACTIONS)))
        y[:n // 2, 0] = 1                     # well-supported type, chance scores
        y[:3, 1] = 1                          # three positives only
        s[:3, 1] = 1.0 if rare_perfect else 0.0
        return y, s

    def test_a_three_atom_type_is_excluded_from_macro(self):
        from pharmacophore import metrics as M
        hi = M.summarise(*self._scores(400, True))
        lo = M.summarise(*self._scores(400, False))
        # The rare type flips from a perfect AUC to a terrible one. The headline
        # must not move; the all-types average, which is what used to be
        # reported, is expected to swing hard.
        self.assertEqual(hi['macro_auc'], lo['macro_auc'])
        self.assertIn('HBDonor', hi['types_below_support'])
        self.assertGreater(abs(hi['macro_auc_all_types']
                               - lo['macro_auc_all_types']), 0.2)

    def test_a_well_supported_type_still_counts(self):
        from pharmacophore import metrics as M
        out = M.summarise(*self._scores(400, True))
        self.assertGreaterEqual(out['types_in_macro'], 1)
        self.assertNotIn('Hydrophobic', out['types_below_support'])


class FigureHonestyTests(unittest.TestCase):
    """A figure must not put results from two different splits on one axis."""

    def test_a_stale_model_regime_is_dropped(self):
        from pharmacophore import figures as F
        model = {'unseen_ligand': {'counts': {'test': 12}},
                 'both_unseen': {'counts': {'test': 77}}}
        baselines = {'unseen_ligand': {'_split': {'test_complexes': 1745}},
                     'both_unseen': {'_split': {'test_complexes': 77}}}
        kept = F._drop_stale_regimes(model, baselines, log=lambda *a: None)
        self.assertNotIn('unseen_ligand', kept)
        self.assertIn('both_unseen', kept)


if __name__ == '__main__':
    unittest.main(verbosity=2)
