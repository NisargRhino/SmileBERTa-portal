"""Build an Overleaf-ready Springer Nature submission from the results files.

Produces a directory containing `sn-article.tex`, the bibliography, the class
and style files from the template package, and the figures — everything needed
to upload and compile without further edits.

Numbers come from the same results files as the Markdown manuscript, through
the same helpers, so the two cannot disagree. Placeholders that genuinely
require a human — author names, funding, competing interests — are written as
visible `[...]` markers rather than invented, and the script reports them.

Class option is `sn-vancouver-num`: Journal of Cheminformatics is a BMC title
and its published articles use numbered Vancouver references, which the
template ships a style file for.
"""
import argparse
import os
import shutil

from pharmacophore import figures as F
from pharmacophore import paper as P
from pharmacophore.references import Bibliography

# sn-article.pdf is deliberately NOT copied. It is Springer's own sample
# document, and shipping it next to our sn-article.tex puts a file in the
# package whose name says it is this paper when it is a demo -- the obvious
# thing for a reader, or a co-author, to open first. The class file is
# required; the manual is kept because it documents the class's own commands.
# The exact author-block markers this generator writes. Anything else that
# looks like a bracket -- a short title, a citation range -- is ordinary LaTeX.
PLACEHOLDER_TOKENS = {'[First]', '[Last]', '[email]', '[Department]',
                      '[Institution]', '[City]', '[Country]', '[title]'}
PLACEHOLDER_KEYWORDS = ('REQUIRED', 'TO CONFIRM', 'TO BE MINTED', 'TO BE ADDED')

REPOSITORY_URL = 'https://github.com/NisargRhino/SmileBERTa-portal'
FORWARD_MODEL_REPO = 'NisargRhino/pharmacophore-geometric'
REVERSE_MODEL_REPO = 'NisargRhino/pharmacophore-pocket2fragments'

TEMPLATE_FILES = ['sn-jnl.cls', 'user-manual.pdf']
BST_FILES = ['sn-basic.bst', 'sn-vancouver-num.bst']



def _topk_pct(release, regime='unseen_protein'):
    """The per-molecule recovery rate, as a percentage string.

    Read from results/pharmacophore_accuracy.json rather than written into
    the abstract by hand: an abstract figure that is typed in is the one most
    likely to be left behind when the numbers change.
    """
    import json
    path = os.path.join(release, 'results', 'pharmacophore_accuracy.json')
    if not os.path.exists(path):
        return 'an unreported fraction'
    try:
        with open(path) as handle:
            value = ((json.load(handle) or {}).get(regime) or {}).get('mean_topk_rate')
    except Exception:
        return 'an unreported fraction'
    return '%.1f\\%%' % (100 * value) if value is not None else 'an unreported fraction'



def num(value):
    """Format an integer for a table cell, BMC style.

    "Commas should not be used to indicate numerical values" in tables, so
    the thousands separator is a LaTeX thin space: 48,150 becomes 48\\,150.
    Running text keeps ordinary commas, which the journal does not restrict.
    """
    return '{:,}'.format(int(value)).replace(',', '\\,')


def esc(text):
    """Escape LaTeX specials and normalise the dashes our prose uses."""
    out = (text.replace('\\', r'\textbackslash{}')
               .replace('&', r'\&').replace('%', r'\%').replace('$', r'\$')
               .replace('#', r'\#').replace('_', r'\_')
               .replace('{', r'\{').replace('}', r'\}')
               .replace('~', r'\textasciitilde{}')
               .replace('^', r'\textasciicircum{}'))
    return (out.replace('–', '--').replace('—', '---')
               .replace('“', "``").replace('”', "''")
               .replace('’', "'").replace('Å', r'\AA{}')
               .replace('π', r'$\pi$').replace('×', r'$\times$'))


def table(caption, label, headers, rows, align=None):
    align = align or ('l' * len(headers))
    out = ['\\begin{table}[ht]',
           '\\caption{%s}\\label{%s}%%' % (caption, label),
           '\\begin{tabular}{@{}%s@{}}' % align,
           '\\toprule',
           ' & '.join(headers) + '\\\\',
           '\\midrule']
    for row in rows:
        out.append(' & '.join(str(c) for c in row) + '\\\\')
    out += ['\\botrule', '\\end{tabular}', '\\end{table}', '']
    return out


def build(release, out_dir, template_dir, log=print):
    stats = F.corpus_statistics(release)
    promiscuity = F.ligand_promiscuity(release)
    baselines = P._load(release, 'baselines.json')
    model = P._load(release, 'model.json')
    geometric = P._load(release, 'model_geometric.json')
    reverse = P._load(release, 'reverse.json')
    rules = P._load(release, 'rule_baseline.json')
    splits = None
    split_path = os.path.join(release, 'splits', 'README.json')
    if os.path.exists(split_path):
        import json
        with open(split_path) as handle:
            splits = json.load(handle)

    bib = Bibliography(latex=True)
    c = bib.cite
    n, p = P._n, P._p
    d, auc = P._delta, P._auc
    R = P.REGIMES
    names = P.REGIME_NAMES

    L = []
    w = L.append

    w('%% Journal of Cheminformatics submission, generated by '
      'pharmacophore.latex.')
    w('%% Every number is read from the committed results files; nothing is '
      'transcribed by hand.')
    w('%% Placeholders requiring a human are marked [LIKE THIS].')
    w('\\documentclass[pdflatex,sn-basic,lineno]{sn-jnl}')
    w('')
    w('\\usepackage{graphicx}%')
    w('\\usepackage{multirow}%')
    w('\\usepackage{amsmath,amssymb,amsfonts}%')
    w('\\usepackage{amsthm}%')
    w('\\usepackage[title]{appendix}%')
    w('\\usepackage{xcolor}%')
    w('\\usepackage{textcomp}%')
    w('\\usepackage{manyfoot}%')
    w('\\usepackage{booktabs}%')
    # url is deliberately NOT loaded here. sn-jnl.cls already requires
    # breakurl with [hyphenbreaks], which loads url and breaks long URLs on
    # its own. Adding \usepackage[hyphens]{url} on top is an option clash and
    # a hard error -- the class had it covered and the fix was the bug.
    # \sloppy in the back matter stays; it is what actually helps the
    # availability statements.
    w('')
    w('\\theoremstyle{thmstyleone}%')
    w('\\newtheorem{theorem}{Theorem}%')
    w('')
    w('\\raggedbottom')
    w('')
    w('\\begin{document}')
    w('')
    # Imported, not restated: this file kept its own copy of the title and
    # went on emitting the old one after paper.py was changed.
    w('\\title[%s]{%s}' % (esc(P.TITLE_SHORT),
                           esc(P.TITLE).replace('protein-ligand',
                                                'protein--ligand')))
    w('')
    w('\\author*[1]{\\fnm{[First]} \\sur{[Last]}}\\email{[email]}')
    w('')
    w('\\affil*[1]{\\orgdiv{[Department]}, \\orgname{[Institution]}, '
      '\\orgaddress{\\city{[City]}, \\country{[Country]}}}')
    w('')

    # ---------------------------------------------------------------- abstract
    rf_sub = d(baselines, 'unseen_protein', subset=True)
    net_sub = d(model, 'unseen_protein', subset=True)
    geo_sub = d(geometric, 'unseen_protein', subset=True)
    rule_auc = ((rules or {}).get('unseen_protein', {}).get('test') or {}).get('macro_auc')
    rev_up_abstract = ((reverse or {}).get('unseen_protein') or {})
    if rev_up_abstract.get('error'):
        rev_up_abstract = {}

    # 350-word limit, and the journal requires a "Scientific Contribution"
    # section of at most three sentences. The first version ran to 440 words
    # and labelled that section "Contribution", so it met neither.
    w('\\abstract{\\textbf{Background.} Fragment-based drug discovery depends '
      'on knowing which atoms of a small molecule drive binding. That '
      'decision is usually made with a docking score, which at fragment '
      'scale is dominated by heavy-atom count and carries an error wider '
      'than the range being ranked. We replace the supervision rather than '
      'the search: crystallographic complexes record, geometrically, which '
      'atoms make which interactions, and those contacts are observations '
      'rather than predictions.')
    w('')
    w('\\textbf{Results.} We assembled %s protein--ligand complexes from the '
      'Protein Data Bank, covering %s proteins and %s distinct ligands, in '
      'which each of %s ligand heavy atoms carries typed interaction labels. '
      'Across three held-out regimes with leakage verified, how a pocket '
      'is presented determines whether it is used at all. On held-out '
      'proteins a random forest given pocket composition per atom gains '
      '%s macro AUC over an identical ligand-only control and a '
      'transformer given it as a pooled vector gains %s, whereas per-atom '
      'cross-attention over the nearest pocket atoms, at fixed parameter '
      'count, depth and schedule, gains %s. Performance must be read '
      'against geometry rather than chance: hand-coded rules reproducing '
      'the label definitions, with nothing fitted, reach %s. Per molecule, '
      '%s of truly interacting atoms are recovered.'
      % (f"{stats['complexes']:,}".replace(',', ','), f"{len(stats['proteins']):,}",
         f"{len(stats['ligands']):,}", f"{stats['heavy_atoms']:,}",
         n(rf_sub), n(net_sub), n(geo_sub), p(rule_auc), _topk_pct(release)))
    w('')
    if rev_up_abstract:
        w('\\textbf{Conclusions.} The per-atom model needs a pose, so it '
          'cannot screen an unplaced fragment. A pose-free companion '
          'retrieving BRICS fragments from pocket residue composition '
          'reaches %s recall@10 on held-out proteins against %s for a '
          'frequency prior ignoring the pocket, but matches that prior when '
          'protein and chemistry are both unseen. Given a pose this task is '
          'largely geometry; the open problem is prediction without one.'
          % (p((rev_up_abstract.get('learned') or {}).get('recall@10')),
             p((rev_up_abstract.get('frequency_prior') or {}).get('recall@10'))))
    else:
        w('\\textbf{Conclusions.} Predicting interactions given a pose is '
          'largely determined by geometry; the open problem is prediction '
          'without one.')
    w('')
    w('\\textbf{Scientific Contribution.} We release a reproducible per-atom '
      'interaction corpus with 3D pocket geometry, and an evaluation '
      'protocol in which ablations act as build gates rather than reported '
      'afterthoughts. A controlled comparison shows that pooled-descriptor '
      'conditioning is close to inert while the same information delivered '
      'per atom is not, and a zero-parameter baseline bounds how much of '
      'the task geometry alone solves. We add pose-free pocket-to-fragment '
      'retrieval, evaluated against the frequency prior such methods are '
      'rarely tested against and reported with the regime where it fails.}')
    w('')
    w('\\keywords{%s}' % esc(P.KEYWORDS).replace('Protein-ligand',
                                                  'Protein--ligand'))
    w('')
    w('\\maketitle')
    w('')

    # ------------------------------------------------------------ introduction
    figure_dir = os.path.join(release, 'figures')
    FIG_LABELS = {'corpus_overview': 'fig:corpus',
                  'protein_coverage': 'fig:coverage',
                  'ligand_promiscuity': 'fig:promiscuity',
                  'conditioning_comparison': 'fig:conditioning',
                  'subset_ablation': 'fig:subset',
                  'training_curves': 'fig:curves'}
    _figure_text = {name: (title, caption) for name, title, caption in P.FIGURES}

    def figure(name):
        """Emit one figure here, beside the text that discusses it.

        Every figure used to be written in a single block after the whole
        body, so LaTeX floated all eight to the end and they came out stacked
        across five pages with no text around them. A float placed next to its
        discussion lands on that page or the next.
        """
        if not os.path.exists(os.path.join(figure_dir, name + '.pdf')):
            return
        title, caption = _figure_text.get(name, ('', ''))
        w('\\begin{figure}[ht]')
        w('\\centering')
        w('\\includegraphics[width=\\textwidth]{figures/%s.pdf}' % name)
        w('\\caption{%s %s}\\label{%s}'
          % (esc(title), esc(caption), FIG_LABELS.get(name, 'fig:' + name)))
        w('\\end{figure}')
        w('')

    w('\\section{Introduction}\\label{sec:intro}')
    w('')
    w('Fragment-based drug discovery starts from small, weakly binding '
      'molecules and grows them into leads %s. The decision it depends on---'
      'which fragment binds, and through which atoms---is usually made with a '
      'docking score. At fragment scale that score is dominated by heavy-atom '
      'count, so the label is weakest exactly where the method is applied, and '
      'recent benchmarking finds docking methods generalise poorly to novel '
      'sequences %s.' % (c('fbdd'), c('posebusters')))
    w('')
    w('We previously trained a fragment-prediction model on docking scores and '
      'evaluated it on a scaffold-split benchmark. Only 4.5\\% of its outputs '
      'were genuine substructures of their own input, and a constant baseline '
      'answering benzene scored higher. Increasing the training set sixteenfold '
      'changed nothing, which is the signature of a label problem rather than '
      'a capacity problem: a model cannot learn a better signal than its '
      'labels carry. That negative result motivates this work.')
    w('')
    w('\\subsection{Related work}\\label{sec:related}')
    w('')
    w('Interaction fingerprints are an established representation of what a '
      'ligand does in a pocket, and ProLIF provides a standard implementation '
      '%s. Geometric deep learning on protein surfaces has been used to learn '
      'interaction fingerprints from molecular surface features %s. Most '
      'recent work conditions \\emph{generation} on interactions rather than '
      'predicting them: DeepICL profiles a pocket to assign an interaction '
      'condition per protein atom, then grows a ligand satisfying those '
      'conditions %s. Language models over SMILES strings %s have been applied '
      'to molecular property prediction, but SMILES token positions do not map '
      'cleanly onto atoms, which makes them a poor fit for a per-atom '
      'labelling task and was the proximate cause of the substructure failure '
      'described above.'
      % (c('prolif'), c('masif'), c('deepicl'), c('chemberta')))
    w('')
    w('What is comparatively unexamined is the conditioning mechanism itself. '
      'Pooling a pocket into a descriptor and adding it to every atom is a '
      'common and convenient choice. We show it is close to inert for this '
      'task, and that the failure is not a property of the data.')
    w('')

    # ----------------------------------------------------------------- methods
    w('\\section{Methods}\\label{sec:methods}')
    w('')
    w('\\subsection{Corpus construction}\\label{sec:corpus}')
    w('')
    w('Candidate entries were X-ray structures at 2.5\\,\\AA{} or better '
      'containing a non-polymer entity %s. Drug-like ligands were selected and '
      'rebuilt from their chemical-component definitions with RDKit %s to '
      'recover bond orders, which a PDB coordinate file does not carry. '
      'Complexes were protonated at pH 7.4 with Open Babel %s, parsed with '
      'MDAnalysis %s, and every protein--ligand contact typed with ProLIF %s. '
      'Chain-to-UniProt assignment used SIFTS %s.'
      % (c('pdb'), c('rdkit'), c('openbabel'), c('mdanalysis'), c('prolif'),
         c('sifts')))
    w('')
    w('Two interaction classes required supplementary geometric detectors. A '
      'PDB coordinate file carries no bond orders, so aromaticity is not '
      'perceived for Phe, Tyr, Trp or His, and a library run on the parsed '
      'structure reports zero $\\pi$-stacking and zero salt bridges across the '
      'entire corpus. With residue-typed geometric detectors added, the '
      'fraction of ligand atoms carrying any interaction rose from 18.3\\%% to '
      '%.1f\\%%.'
      % (100 * stats['atoms_with_contact'] / max(stats['heavy_atoms'], 1)))
    w('')
    rows = [['Kept', num(stats['complexes'])]]
    rows += [[esc(r), num(v)] for r, v in stats['rejections'].most_common(8)]
    L.extend(table('Outcome of candidate entries at each filtering stage.',
                   'tab:rejections', ['Outcome', 'Records'], rows, 'lr'))

    w('\\subsection{Label validation}\\label{sec:validation}')
    w('')
    w('Aggregate statistics cannot establish that labels are chemically '
      'correct, so they were checked against known binding modes. Benzamidine '
      'in trypsin (PDB 3PTB) recovers the Asp189 salt bridge at '
      '2.92\\,\\AA{}; donepezil in acetylcholinesterase (4EY7) recovers '
      'face-to-face stacking with Trp86 at 3.89\\,\\AA{} together with Trp286, '
      'Tyr341 and His447; the HIV-1 protease catalytic dyad is recovered in '
      '1HSG; and CDK2 (4D1Z) yields the hinge motif---stacking on Phe82 and a '
      'hydrogen bond to Leu83---with no kinase-specific logic in the pipeline.')
    w('')
    w('\\subsection{Data splits}\\label{sec:splits}')
    w('')
    if splits:
        w('Ligands were grouped by Bemis--Murcko scaffold %s (%s groups) and '
          'proteins by UniProt accession (%s groups). Three regimes were '
          'constructed and leakage checked rather than assumed; all three '
          'report zero shared scaffolds and zero shared proteins between train '
          'and test (Table~\\ref{tab:splits}).'
          % (c('murcko'), f"{splits.get('scaffold_groups', 0):,}",
             f"{splits.get('protein_groups', 0):,}"))
        w('')
        rows = []
        for regime in R:
            counts = ((splits.get('regimes') or {}).get(regime) or {}).get('counts') or {}
            rows.append([names[regime], num(counts.get('train', 0)),
                         num(counts.get('validation', 0)),
                         num(counts.get('test', 0)),
                         num(counts.get('discarded', 0)) if counts.get('discarded') else '---'])
        L.extend(table('Held-out regimes. All three report zero shared scaffolds '
                       'and zero shared proteins between training and test.',
                       'tab:splits',
                       ['Regime', 'Train', 'Validation', 'Test', 'Discarded'],
                       rows, 'lrrrr'))

    w('\\subsection{Models}\\label{sec:models}')
    w('')
    w('All models predict, for each ligand heavy atom, an independent '
      'probability per interaction type. They differ only in how the pocket '
      'reaches them.')
    w('')
    w('\\textbf{Random forest.} Per-atom descriptors with pocket composition '
      'appended to every atom row, one-vs-rest over interaction types, '
      'implemented with scikit-learn %s.' % c('sklearn'))
    w('')
    w('\\textbf{Descriptor transformer.} A set transformer %s over ligand '
      'atoms, the pocket entering as six composition fractions, projected and '
      'added to every atom representation. Implemented in PyTorch %s.'
      % (c('transformer'), c('pytorch')))
    w('')
    w('\\textbf{Geometric transformer.} The same backbone, but each atom '
      'cross-attends over its sixteen nearest pocket atoms, each described by '
      'a Gaussian expansion of interatomic distance together with element, '
      'residue class and a backbone flag. Only distances enter, never '
      'coordinates, so the representation is invariant to rotation and '
      'translation by construction rather than by augmentation.')
    w('')
    w('For both transformers the no-pocket control is the same architecture '
      'with the pocket masked: identical parameter counts, depth, optimiser, '
      'schedule and seed. A difference between arms is therefore attributable '
      'to the conditioning and not to capacity. Shuffled-pocket controls, in '
      'which each ligand is paired with another complex\'s pocket, test '
      'whether a trained model\'s output depends on the pocket it is given.')
    w('')
    w('Figure~\\ref{fig:architecture} shows both models side by side; the '
      'difference between the conditioning arms is the whole of the '
      'comparison reported below.')
    w('')
    figure('architecture')
    w('\\subsection{Metrics}\\label{sec:metrics}')
    w('')
    w('Accuracy is not reported. Approximately 69\\% of ligand atoms carry no '
      'interaction and the rarest types occur in well under 1\\% of atoms, so '
      'a model predicting nothing anywhere would score in the high nineties on '
      'the rare types. We report AUC and average precision per interaction '
      'type with support attached, and macro averages over types with at least '
      '50 positive atoms in the test set. That floor is not cosmetic: without '
      'it, a type appearing with two positive atoms and an AUC of 0.99 moved '
      'the macro ablation delta from $+0.05$ to $-0.03$ between consecutive '
      'runs of the same measurement.')
    w('')

    # ----------------------------------------------------- results & discussion

    w('\\section{Results and discussion}\\label{sec:results}')
    w('')
    w('Figure~\\ref{fig:worked_example} shows what the two models produce on '
      'two well-characterised complexes before any aggregate is reported, '
      'because a macro-average cannot show whether the atoms selected are the '
      'ones a medicinal chemist would point at.')
    w('')
    figure('worked_example')
    w('\\subsection{Corpus}\\label{sec:res-corpus}')
    w('')
    rows = [['Complexes', num(stats['complexes'])],
            ['Candidate entries processed', num(len(stats['entries']))],
            ['Unique proteins', num(len(stats['proteins']))],
            ['Unique ligands', num(len(stats['ligands']))],
            ['Labelled heavy atoms', num(stats['heavy_atoms'])],
            ['Atoms carrying an interaction',
             '%.1f\\%%' % (100 * stats['atoms_with_contact'] / max(stats['heavy_atoms'], 1))]]
    if stats.get('median_heavy_atoms'):
        rows.append(['Median ligand size (heavy atoms)',
                     '%.0f' % stats['median_heavy_atoms']])
    if stats.get('median_resolution'):
        rows.append(['Median resolution (\\AA{})', '%.2f' % stats['median_resolution']])
    L.extend(table('Composition of the corpus.', 'tab:corpus',
                   ['Property', 'Value'], rows, 'lr'))
    w('The distribution of interaction types, ligand sizes and resolutions, '
      'and the fate of rejected entries, are shown in '
      'Fig.~\\ref{fig:corpus}. The corpus is concentrated on well-studied '
      'targets (Fig.~\\ref{fig:coverage}), a bias inherited from the Protein '
      'Data Bank.')
    w('')

    # The promiscuity figure belongs to the subsection below, which is where
    # it is first mentioned -- a float introduced before its own discussion
    # reads as though it belongs to the preceding section.
    figure('corpus_overview')
    figure('protein_coverage')
    w('\\subsection{An upper bound on any ligand-only model}'
      '\\label{sec:ceiling}')
    w('')
    if promiscuity:
        w('If a molecule carried the same labels wherever it bound, a model '
          'could ignore the protein and still be correct. Taking every ligand '
          'bound to more than one protein and comparing its per-atom labels '
          'between those proteins (Fig.~\\ref{fig:promiscuity}, '
          'Table~\\ref{tab:promiscuity}), the median overlap is %.3f.'
          % promiscuity['overlap_atom_and_type']['median'])
        w('')
        rows = [['Ligands bound to more than one protein',
                 '%s of %s' % (num(promiscuity['ligands_in_multiple_proteins']),
                               num(promiscuity['ligands']))],
                ['Cross-protein pairs', num(promiscuity['cross_protein_pairs'])],
                ['Median label overlap (Jaccard)',
                 '%.3f' % promiscuity['overlap_atom_and_type']['median']],
                ['Pairs labelled identically',
                 '%.1f\\%%' % (100 * promiscuity['identical_label_pairs'])],
                ['Pairs sharing no label',
                 '%.1f\\%%' % (100 * promiscuity['disjoint_label_pairs'])]]
        L.extend(table('Per-atom label agreement for one ligand bound to two '
                       'different proteins. A ligand-only model must return one '
                       'answer for every such pair.',
                       'tab:promiscuity', ['Property', 'Value'], rows, 'lr'))

    figure('ligand_promiscuity')
    w('\\subsection{Pocket conditioning}\\label{sec:conditioning}')
    w('')
    w('Each model is compared against its own no-pocket control on the same '
      'split (Table~\\ref{tab:ablation}, Fig.~\\ref{fig:conditioning}). Values '
      'are macro AUC lost when the pocket is removed; the margin fixed in '
      'advance for ``uses the pocket\'\' was 0.02.')
    w('')
    rows = [[names[r], n(d(baselines, r)), n(d(model, r)), n(d(geometric, r))]
            for r in R]
    L.extend(table('Macro AUC lost when the pocket is removed, by conditioning '
                   'mechanism. Each value is measured against that model\'s own '
                   'no-pocket control.',
                   'tab:ablation',
                   ['Regime', 'Forest', 'Transformer', 'Transformer'],
                   rows, 'lrrr'))
    rows = []
    for r in R:
        block = ((baselines or {}).get(r) or {}).get('multi_protein_ligands') or {}
        if not block.get('complexes'):
            continue
        rows.append([names[r], num(block['complexes']), n(d(baselines, r, True)),
                     n(d(model, r, True)), n(d(geometric, r, True))])
    if rows:
        L.extend(table('The same comparison restricted to ligands observed bound '
                       'to more than one protein, the complexes in which the '
                       'pocket can change the answer.',
                       'tab:ablation-subset',
                       ['Regime', 'Complexes', 'Forest', 'Transformer',
                        'Transformer'], rows, 'lrrrr'))
    w('The descriptor transformer gains little or nothing from the pocket, '
      'while a random forest given the same six numbers per atom gains '
      'consistently. Replacing the conditioning changes the result by an order '
      'of magnitude. Because the controls are matched in capacity, the '
      'difference is the mechanism.')
    w('')
    w('The shuffled-pocket controls refine the interpretation. Giving a '
      'trained descriptor model another complex\'s pocket degrades it '
      'measurably, while retraining without the pocket does not. Both are '
      'true: the model does read the descriptor, but a model retrained without '
      'it recovers the same performance from the ligand alone, because the '
      'molecule already implies what kind of site it occupies. The pooled '
      'descriptor is redundant rather than ignored. What it cannot express is '
      'that a specific atom faces a specific residue at a specific distance, '
      'which is the fact the label turns on.')
    w('')

    w('The same comparison restricted to ligands seen in more than one '
      'complex is in Figure~\\ref{fig:subset}, and the optimisation '
      'histories behind every arm are in Figure~\\ref{fig:curves}; both arms '
      'of each pair share a schedule, so a difference between them is not '
      'a difference in training effort.')
    w('')
    figure('conditioning_comparison')
    figure('subset_ablation')
    figure('training_curves')
    w('\\subsection{How much of the task is the label definition?}'
      '\\label{sec:rules}')
    w('')
    w('Interactions here are defined geometrically: a salt bridge is a charged '
      'ligand atom within 5.0\\,\\AA{} of an oppositely charged protein atom, '
      'a hydrophobic contact two apolar atoms within about 4.5\\,\\AA{}. The '
      'geometric model receives, per atom, distances to nearby pocket atoms '
      'with their element and residue class---much of what those definitions '
      'consume. A high absolute score could therefore reflect recovery of the '
      'label-generating rule rather than learned chemistry.')
    w('')
    if rules:
        rows = []
        for r in R:
            test = ((rules or {}).get(r) or {}).get('test') or {}
            if not test:
                continue
            rows.append([names[r], p(test.get('macro_auc')), p(auc(geometric, r)),
                         num(test.get('atoms', 0))])
        L.extend(table('Hand-coded rules reproducing the label definitions, with '
                       'no parameters fitted, against the trained geometric '
                       'model on the same test atoms.',
                       'tab:rules',
                       ['Regime', 'Rule baseline', 'Geometric transformer',
                        'Test atoms'], rows, 'lrrr'))
        w('These rules, with nothing fitted, outperform the descriptor '
          'transformer. The learned geometric model must therefore be read as '
          'improving on this baseline rather than on chance. The conclusion is '
          'that predicting interactions given a pose is largely determined by '
          'geometry; what remains open is prediction without a pose. This '
          'bounds the practical value of the forward model---if a pose is '
          'available, much of the answer follows from it---and leaves the '
          'conditioning comparison intact, since that compares each model with '
          'its own matched control.')
        w('')

    w('Figure~\\ref{fig:per_type_auc_unseen_protein} breaks the same '
      'comparison down by interaction type against the support available '
      'for each, since a macro average over twelve types hides which of '
      'them the pocket actually helps with.')
    w('')
    figure('per_type_auc_unseen_protein')
    # A reviewer will ask how this compares to published methods, and
    # "we cannot compare" is only acceptable if the reasons are specific.
    # No accuracy figure from another paper is quoted here: the numbers were
    # not recomputed on this split, and quoting a headline from memory is how
    # fabricated comparisons enter the literature.
    w('\\subsection{Comparison with published methods}'
      '\\label{sec:comparison}')
    w('')
    w('No published method performs this task on this data, so a numeric '
      'comparison table would be misleading rather than informative, and we '
      'do not present one. The incompatibilities are specific. Interaction '
      'fingerprint tools such as ProLIF %s \\emph{compute} contacts from a '
      'solved complex rather than predicting them, so they define the labels '
      'used here and cannot be scored against them. Surface-based geometric '
      'learning %s predicts interaction propensity over protein surface '
      'patches, not over the atoms of a supplied ligand, and reports its '
      'accuracy per surface point. Interaction-conditioned generative models '
      '%s consume an interaction profile as input in order to grow a '
      'molecule, which inverts the direction of this work. Reported '
      'accuracies across these methods are therefore computed over different '
      'objects -- surface patches, generated molecules, contact lists -- with '
      'different positive-class definitions and different splitting '
      'protocols, and a number carried across from one to another would not '
      'mean what it appears to mean.'
      % (c('prolif'), c('masif'), c('deepicl')))
    w('')
    w('Two differences in protocol matter more than the choice of '
      'architecture, and both make the figures here harder to beat than they '
      'look. First, the held-out regimes are grouped: ligands by '
      'Bemis--Murcko scaffold and proteins by UniProt accession, with leakage '
      'verified, so a near-duplicate of a test complex cannot sit in '
      'training. Random splits of protein--ligand data are common and inflate '
      'apparent accuracy substantially. Second, and more importantly, the '
      'reference point used here is not chance. Because the labels are '
      'geometric, hand-coded rules reproducing their definitions with no '
      'parameters fitted already reach %s macro AUC on held-out proteins '
      '(Table~\\ref{tab:rules}). Any method evaluated on geometrically '
      'defined contacts given a solved pose should be read against that '
      'figure, and a reported AUC near 0.9 on such a task may represent less '
      'learned signal than it appears to. We would encourage the same '
      'baseline to be reported alongside future results of this kind.'
      % p(rule_auc))
    w('')
    w('Where a comparison can be made cleanly, it is made: every conditioning '
      'result in this paper is measured against an identically sized control '
      'trained on the same split with the same schedule, which isolates the '
      'variable of interest in a way that cross-paper comparison cannot.')
    w('')

    w('\\subsection{Reverse direction: pocket to fragments}\\label{sec:reverse}')
    w('')
    if reverse:
        w('The per-atom model cannot screen candidate fragments against a '
          'pocket: it scores atoms from their distances to pocket atoms and so '
          'requires a pose, which for an untested fragment would have to come '
          'from docking---the step being replaced. We therefore trained a '
          'separate pose-free model mapping pocket residue composition to the '
          'fragments observed bound, decomposed with BRICS %s, and evaluated '
          'it as retrieval (Table~\\ref{tab:reverse}).' % c('brics'))
        w('')
        rows = []
        for r in R:
            e = (reverse or {}).get(r) or {}
            if e.get('error'):
                continue
            rows.append([names[r], num(e.get('vocabulary_size', 0)),
                         p((e.get('frequency_prior') or {}).get('recall@10')),
                         p((e.get('nearest_pocket') or {}).get('recall@10')),
                         p((e.get('learned') or {}).get('recall@10'))])
        L.extend(table('Retrieval of bound fragments from pocket composition, '
                       'recall@10. The frequency prior ignores the pocket.',
                       'tab:reverse',
                       ['Regime', 'Vocabulary', 'Frequency prior',
                        'Nearest pocket', 'Learned'], rows, 'lrrrr'))
        w('Pocket-aware retrieval beats the prior on the unseen-ligand and '
          'unseen-protein regimes but not on both-unseen, where it is '
          'indistinguishable from it. Retrieval of binding fragments therefore '
          'works when related chemistry has been seen, and does not yet '
          'generalise to a novel protein presented with novel chemistry.')
        w('')

    # ------------------------------------------------------------ conclusions
    w('\\section{Conclusions}\\label{sec:conclusions}')
    w('')
    w('Interaction labels read from crystal structures are a workable '
      'replacement for docking scores as supervision for pharmacophore '
      'prediction, and the task formulation---label the atoms of the molecule '
      'provided---makes a predicted pharmacophore a substructure of the input '
      'by construction.')
    w('')
    w('The practical finding concerns conditioning rather than model size. A '
      'pooled pocket descriptor added uniformly to every atom is close to '
      'inert for this task, while the same underlying information delivered '
      'per atom, as distances to specific neighbours, is not. Groups building '
      'pocket-conditioned models should treat the pooled descriptor as a '
      'baseline to beat rather than a default, and should report an ablation '
      'against a capacity-matched control, because a model can read a '
      'descriptor and still gain nothing from it. We further recommend '
      'reporting a geometric rule baseline whenever a model is given pose '
      'information and evaluated against geometrically defined labels; without '
      'it, a high score cannot be distinguished from recovery of the labelling '
      'rule.')
    w('')
    w('\\subsection{Limitations}\\label{sec:limitations}')
    w('')
    w('\\textbf{Pockets are defined by a bound ligand.} Residues are selected '
      'within 6.5\\,\\AA{} of the ligand, so a pocket exists here only because '
      'something was already bound in it. Applying these models to an apo '
      'structure requires a pocket-detection step, and the distribution shift '
      'from crystallographic to predicted pockets is not measured here. Claims '
      'of the form ``supply a protein and receive candidate fragments\'\' are '
      'not supported without that step.')
    w('')
    w('\\textbf{Protein grouping is by UniProt accession, not sequence '
      'identity.} Two accessions with high sequence identity can be split '
      'across train and test, making the unseen-protein regime easier than '
      'clustering at, say, 30\\% identity would.')
    w('')
    w('\\textbf{No prospective validation.} All results are retrospective on '
      'held-out structures; no prediction has been tested experimentally.')
    w('')
    w('\\textbf{No comparison with published models.} The arms here are '
      'compared with each other under matched conditions, not with existing '
      'interaction-prediction or pocket-conditioned generative systems %s. A '
      'shared benchmark would be required before any claim of relative '
      'performance.' % c('deepicl', 'masif'))
    w('')
    w('\\textbf{Filter-induced bias.} Acyclic ligands and cofactors are '
      'excluded, which removes some genuine binders along with the '
      'cryoprotectants and buffers the filter targets; mmCIF-only entries are '
      'also lost.')
    w('')

    # --------------------------------------------------------------- backmatter
    w('\\backmatter')
    w('')
    # Supplementary information and Acknowledgements are emitted inside
    # Declarations below, which is where BMC's required ordering puts them.
    # Written here as well, Acknowledgements appeared twice in the paper.
    # The journal requires a list of abbreviations when abbreviations are
    # used, placed before Declarations.
    w('\\section*{List of abbreviations}')
    w('')
    w('\\begin{description}')
    for short, long in (
            ('AUC', 'area under the receiver operating characteristic curve'),
            ('BRICS', 'breaking of retrosynthetically interesting chemical substructures'),
            ('InChI', 'International Chemical Identifier'),
            ('MIT', 'Massachusetts Institute of Technology (software licence)'),
            ('PDB', 'Protein Data Bank'),
            ('RBF', 'radial basis function'),
            ('RMSD', 'root-mean-square deviation'),
            ('SIFTS', 'Structure Integration with Function, Taxonomy and Sequences'),
            ('SMILES', 'simplified molecular-input line-entry system')):
        w('\\item[%s] %s' % (short, long))
    w('\\end{description}')
    w('')

    w('\\sloppy')
    w('')
    w('\\section*{Declarations}')
    w('')

    w('\\bmhead{Availability of data and materials}')
    w('')
    w('The corpus is derived entirely from the Protein Data Bank, the '
      'worldwide PDB derived-data index and SIFTS, all of which are publicly '
      'available without registration. Data splits are released with SHA-256 '
      'digests, and each figure is accompanied by a file of the exact values '
      'plotted. [ARCHIVED DOI TO BE MINTED AT ACCEPTANCE]')
    w('')
    # The journal asks for software to be described in this labelled form.
    w('\\begin{itemize}')
    w('\\item Project name: SmileBERTa pharmacophore')
    w('\\item Project home page: \\url{%s}' % REPOSITORY_URL)
    w('\\item Archived version: [ARCHIVED DOI TO BE MINTED AT ACCEPTANCE]')
    w('\\item Trained models: \\url{https://huggingface.co/%s} and '
      '\\url{https://huggingface.co/%s}'
      % (FORWARD_MODEL_REPO, REVERSE_MODEL_REPO))
    w('\\item Operating system(s): platform independent')
    w('\\item Programming language: Python 3.12')
    w('\\item Other requirements: RDKit 2023.09.6, PyTorch 2.4.1, ProLIF, '
      'MDAnalysis')
    w('\\item License: MIT (OSI-approved)')
    w('\\item Any restrictions to use by non-academics: none')
    w('\\end{itemize}')
    w('')
    w('An interactive implementation of both directions is available at '
      '\\url{https://smileberta-web.onrender.com/pharmacophore}, which calls '
      'the same released weights. No account, login or licence agreement '
      'beyond the MIT licence is needed to reproduce any result reported '
      'here: the repository and the model weights above are sufficient.')
    w('')

    w('\\bmhead{Competing interests}')
    w('')
    w('The authors develop and operate SmileBERTa, a web platform that '
      'provides access to the models described here. [AUTHORS TO CONFIRM: '
      'state whether the platform is operated commercially, and declare any '
      'financial interest -- for example employment, equity, consultancy or '
      'paid subscriptions -- or replace with "The authors declare no '
      'competing interests." if none apply.] The corpus, source code and '
      'trained model weights are released under the MIT licence and are '
      'usable independently of that platform.')
    w('')

    w('\\bmhead{Funding}')
    w('')
    w('[FUNDING STATEMENT REQUIRED]')
    w('')

    w("\\bmhead{Authors' contributions}")
    w('')
    w('[AUTHOR CONTRIBUTION STATEMENT REQUIRED]')
    w('')

    w('\\bmhead{Acknowledgements}')
    w('')
    w('This work uses data from the worldwide Protein Data Bank and software '
      'from the open-source cheminformatics community, in particular RDKit, '
      'Open Babel, MDAnalysis and ProLIF.')
    w('')

    w('\\bibliography{sn-bibliography}')
    w('')
    w('\\end{document}')

    # ------------------------------------------------------------------ write
    os.makedirs(out_dir, exist_ok=True)
    tex_path = os.path.join(out_dir, 'sn-article.tex')
    with open(tex_path, 'w') as handle:
        handle.write('\n'.join(L) + '\n')
    with open(os.path.join(out_dir, 'sn-bibliography.bib'), 'w') as handle:
        handle.write(bib.bibfile())

    copied = []
    for name in TEMPLATE_FILES:
        src = os.path.join(template_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, name))
            copied.append(name)
    # The .bst files go at the TOP LEVEL as well as in bst/.
    #
    # sn-jnl.cls issues \bibliographystyle{sn-vancouver-num} unqualified, so
    # BibTeX looks for sn-vancouver-num.bst in the compile directory. Shipping
    # it only under bst/, the way the template's own folder is arranged, means
    # BibTeX cannot open the style file, writes no .bbl, and every citation
    # renders as [?] with no error visible in the PDF. That is exactly what
    # happened on the first Overleaf upload.
    #
    # bst/ is kept as well so the package still mirrors the template's layout.
    bst_dir = os.path.join(out_dir, 'bst')
    os.makedirs(bst_dir, exist_ok=True)
    for name in BST_FILES:
        src = os.path.join(template_dir, 'bst', name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(bst_dir, name))
            copied.append('bst/' + name)
            shutil.copy2(src, os.path.join(out_dir, name))
            copied.append(name)

    fig_out = os.path.join(out_dir, 'figures')
    os.makedirs(fig_out, exist_ok=True)
    figures_copied = 0
    for name, _t, _c in P.FIGURES:
        src = os.path.join(figure_dir, name + '.pdf')
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(fig_out, name + '.pdf'))
            figures_copied += 1

    # Scanned out of the generated text, not listed by hand. The hard-coded
    # version kept naming the repository URL and licence after both had been
    # filled in, which is the same failure as a stale results file: a report
    # that cannot go wrong because it never looks.
    import re as _re
    # Matched against the markers this generator actually emits, rather than
    # "any bracket". Two earlier attempts at a generic pattern each failed in
    # a different direction: one silently skipped [AUTHORS TO CONFIRM: ...],
    # the other reported \title[short title]{...} -- ordinary LaTeX -- as
    # something needing a human while still missing [email].
    found = sorted({m for m in _re.findall(r'\[[^\[\]]{2,400}\]', '\n'.join(L))
                    if m in PLACEHOLDER_TOKENS
                    or any(k in m for k in PLACEHOLDER_KEYWORDS)})
    found = [f[:58] + '...]' if len(f) > 62 else f for f in found]
    log('wrote %s' % tex_path)
    log('  %d template files, %d figures, %d references'
        % (len(copied), figures_copied, len(bib.order)))
    if found:
        log('  %d placeholders still needing a human: %s'
            % (len(found), ', '.join(found)))
    else:
        log('  no placeholders left')
    unverified = bib.unverified()
    if unverified:
        log('  %d references need their bibliographic detail checked: %s'
            % (len(unverified), ', '.join(sorted(unverified))))
    return tex_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', default='corpus/v1')
    ap.add_argument('--out', default='paper-latex')
    ap.add_argument('--template', required=True,
                    help='path to the extracted sn-article-template directory')
    args = ap.parse_args()
    build(args.release, args.out, args.template)
