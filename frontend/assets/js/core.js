/* SmileBERTa shared runtime: config, API client, auth, layout, UI helpers, chemistry helpers. */
(function () {
  'use strict';

  // ── Moved to smileberta.com ───────────────────────────────────────────────
  // Links to the old Render subdomain are already out in the world, in the
  // paper, in model cards and in messages. Send them on, keeping the path,
  // the query and the fragment, so a deep link still lands where it meant to.
  //
  // A static host cannot issue a real 301 for its own default subdomain, so
  // this is a client-side replace. It uses replace() rather than assignment
  // so the old URL does not sit in the back button.
  (function redirectLegacyHost() {
    if (location.hostname !== 'smileberta-web.onrender.com') return;
    try {
      location.replace('https://smileberta.com' + location.pathname
        + location.search + location.hash);
    } catch (e) { /* never block the page over a redirect */ }
  }());

  // ── Config ────────────────────────────────────────────────────────────────
  const PROD_API = 'https://api.smileberta.com';
  const isLocal = ['localhost', '127.0.0.1', ''].includes(location.hostname);
  let override = null;
  try { override = localStorage.getItem('sb_api'); } catch (e) { /* ignore */ }
  const API = (override || (isLocal ? 'http://localhost:5001' : PROD_API)).replace(/\/$/, '');
  // Docking runs on its own lightweight service (no PyTorch) so Vina has enough memory.
  // Dedicated docking VPS, not Render: Vina is CPU-bound and the free tier's
  // ~0.1 shared vCPU made a drug-sized dock take ~30 min (now ~35 s).
  // Hostname is sslip.io over the server's IP — update both if the server is
  // ever rebuilt, or point a real subdomain here. See deploy/README.md.
  const PROD_DOCK_API = 'https://5-161-192-134.sslip.io';
  let dockOverride = null;
  try { dockOverride = localStorage.getItem('sb_dock_api'); } catch (e) { /* ignore */ }
  const DOCK_API = (dockOverride || (isLocal ? API : PROD_DOCK_API)).replace(/\/$/, '');

  // ── Storage helpers ───────────────────────────────────────────────────────
  const store = {
    get(k, d = null) { try { const v = localStorage.getItem(k); return v === null ? d : v; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* ignore */ } },
    del(k) { try { localStorage.removeItem(k); } catch (e) { /* ignore */ } },
    json(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (e) { return d; } },
    setJson(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* ignore */ } },
  };

  // ── Icons (stroke icons, 24×24) ───────────────────────────────────────────
  const P = {
    split: '<path d="M6 3v6a6 6 0 0 0 6 6h0a6 6 0 0 1 6 6"/><path d="M18 3v6a6 6 0 0 1-6 6"/><circle cx="6" cy="3" r="1"/><circle cx="18" cy="3" r="1"/>',
    tag: '<path d="M20.6 13.4 13.4 20.6a2 2 0 0 1-2.8 0L3 13V3h10l7.6 7.6a2 2 0 0 1 0 2.8z"/><circle cx="7.5" cy="7.5" r="1.5"/>',
    merge: '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="12" r="3"/><path d="M9 6h2a4 4 0 0 1 4 4v0M9 18h2a4 4 0 0 0 4-4v0"/>',
    atom: '<circle cx="12" cy="12" r="1.5"/><ellipse cx="12" cy="12" rx="10" ry="4"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(60 12 12)"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(120 12 12)"/>',
    target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    helix: '<path d="M7 3c0 4 10 5 10 9s-10 5-10 9"/><path d="M17 3c0 4-10 5-10 9s10 5 10 9"/><path d="M8.5 7h7M8.5 17h7M10 12h4"/>',
    folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    book: '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/>',
    chevron: '<path d="m6 9 6 6 6-6"/>',
    arrow: '<path d="M5 12h14M13 6l6 6-6 6"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    x: '<path d="M18 6 6 18M6 6l12 12"/>',
    info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    alert: '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    save: '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><path d="M17 21v-8H7v8M7 3v5h8"/>',
    download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5M12 15V3"/>',
    upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5M12 3v12"/>',
    copy: '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    trash: '<path d="M3 6h18M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
    play: '<path d="m6 3 14 9-14 9z"/>',
    zap: '<path d="M13 2 3 14h9l-1 8 10-12h-9z"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    cube: '<path d="M21 16V8a2 2 0 0 0-1-1.7l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.7l7 4a2 2 0 0 0 2 0l7-4a2 2 0 0 0 1-1.7z"/><path d="M3.3 7 12 12l8.7-5M12 22V12"/>',
    camera: '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>',
    refresh: '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    expand: '<path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/>',
    undo: '<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-15-6.7L3 13"/>',
    redo: '<path d="M21 7v6h-6"/><path d="M3 17a9 9 0 0 1 15-6.7L21 13"/>',
    hand: '<path d="M18 11V6a2 2 0 0 0-4 0v5M14 10V4a2 2 0 0 0-4 0v6M10 10.5V6a2 2 0 0 0-4 0v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.9-6-2.4l-3.6-3.6a2 2 0 0 1 2.8-2.8L7 15"/>',
    pen: '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
    eraser: '<path d="m7 21-4.3-4.3a1 1 0 0 1 0-1.4l10-10a1 1 0 0 1 1.4 0l5.6 5.6a1 1 0 0 1 0 1.4L11 21"/><path d="M22 21H7M5 11l9 9"/>',
    link: '<path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7"/><path d="M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7"/>',
    ruler: '<path d="M21.3 15.3 8.7 2.7a1 1 0 0 0-1.4 0L2.7 7.3a1 1 0 0 0 0 1.4l12.6 12.6a1 1 0 0 0 1.4 0l4.6-4.6a1 1 0 0 0 0-1.4z"/><path d="m7.5 10.5 2-2M10.5 13.5l2-2M13.5 16.5l2-2"/>',
    charge: '<circle cx="12" cy="12" r="9"/><path d="M12 8v8M8 12h8"/>',
    eye: '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>',
    eyeOff: '<path d="M17.9 17.9A10 10 0 0 1 12 20c-7 0-11-8-11-8a18.5 18.5 0 0 1 5.1-5.9M9.9 4.2A9 9 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.2 3.2M1 1l22 22"/>',
    search: '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    user: '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    users: '<path d="M17 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9.5" cy="7" r="3.5"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    spark: '<path d="M12 2.6l2.1 5.9 5.9 2.1-5.9 2.1L12 18.6l-2.1-5.9L4 10.6l5.9-2.1z"/><path d="M18.5 15.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z" opacity=".7"/>',
    logout: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/>',
    menu: '<path d="M3 12h18M3 6h18M3 18h18"/>',
    flask: '<path d="M9 3h6M10 3v6L4.5 18.5A2 2 0 0 0 6.2 21h11.6a2 2 0 0 0 1.7-2.5L14 9V3"/><path d="M7 15h10"/>',
    layers: '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    sparkles: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 17l.8 2.2L22 20l-2.2.8L19 23l-.8-2.2L16 20l2.2-.8z"/>',
    file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
    gauge: '<path d="M12 15l3.5-3.5"/><path d="M20.3 18A10 10 0 1 0 3.7 18"/>',
    edit: '<path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.5 2.5a2.1 2.1 0 0 1 3 3L12 15l-4 1 1-4z"/>',
    grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    rotate: '<path d="M21 12a9 9 0 1 1-9-9c2.5 0 4.8 1 6.5 2.7L21 8"/><path d="M21 3v5h-5"/>',
    lock: '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    cpu: '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    activity: '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    // `star` was called for the Academy entry for as long as that entry
    // existed, but no such key was ever defined. `P[name] || ''` renders an
    // empty <svg>, so the Academy was the one menu item with a blank space
    // where every sibling had a glyph, and nothing failed loudly enough to
    // show it. A test now asserts every icon() call site resolves to a path.
    star: '<path d="m12 2.8 2.9 5.9 6.5.9-4.7 4.6 1.1 6.5-5.8-3-5.8 3 1.1-6.5L2.6 9.6l6.5-.9z"/>',
    // The Academy's own mark: a mortarboard, for a course or the Academy itself.
    cap: '<path d="M2 9.5 12 5l10 4.5-10 4.5z"/><path d="M6 11.7v4.1c0 1.5 2.7 2.7 6 2.7s6-1.2 6-2.7v-4.1"/><path d="M22 9.5V15"/>',
    // Completion, for the Academy's progress surfaces.
    trophy: '<path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0z"/><path d="M7 6H4.5A1.5 1.5 0 0 0 3 7.5 3.5 3.5 0 0 0 6.5 11H7M17 6h2.5A1.5 1.5 0 0 1 21 7.5 3.5 3.5 0 0 1 17.5 11H17"/>',
  };
  function icon(name, cls = '') {
    return `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${P[name] || ''}</svg>`;
  }

  const LOGO = `<svg viewBox="0 0 64 64" aria-hidden="true"><defs><linearGradient id="lg-sb" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3b82f6"/><stop offset=".6" stop-color="#22d3ee"/><stop offset="1" stop-color="#2dd4bf"/></linearGradient></defs>
    <g fill="none" stroke="url(#lg-sb)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M22 9 33 15.5v13L22 35 11 28.5v-13z"/><path d="M15 17.6v8.8M22 31l7.6-4.4" stroke-width="2.2" opacity=".8"/>
      <path d="M33 15.5 44 10M33 22l11 0M33 28.5 44 34M44 10l10 12M44 22l10 0M44 34l10-12M44 10v24"/>
      <path d="M14 45c9 10 27 10 36 0"/></g>
    <g fill="url(#lg-sb)"><circle cx="44" cy="10" r="3.6"/><circle cx="44" cy="22" r="3.6"/><circle cx="44" cy="34" r="3.6"/><circle cx="54" cy="22" r="3.6"/><circle cx="14" cy="45" r="2.6"/><circle cx="50" cy="45" r="2.6"/></g></svg>`;

  // Bert is deliberately absent from the registry. He is the way to drive the
  // tools, so he gets the launcher, his own nav entry and a place on the
  // homepage rather than a slot in the list.
  /* ── BEGIN GENERATED REGISTRY ───────────────────────────────────────────
     Generated from config/tools.py by scripts/sync_registry.py.
     Do not edit by hand: edit the registry and run the generator.
     tests/test_registry.py fails if this block is out of date. */
  const TOOLS = [
    {
      "id": "pharmacophore",
      "href": "pharmacophore",
      "icon": "target",
      "title": "Pharmacophore Predictor",
      "desc": "Per-atom interactions, trained on crystal contacts",
      "long": "For every heavy atom of a molecule, which protein interactions it is predicted to make: hydrogen bonds, salt bridges, π-stacking, hydrophobic contact. Trained on contacts measured in crystal structures, not on docking scores. It labels atoms of your own molecule, so the answer is always a real substructure of what you gave it.",
      "category": "predict",
      "tags": [
        "Crystal-trained",
        "pharmacophore",
        "interactions",
        "binding",
        "per-atom"
      ],
      "badge": "Crystal-trained",
      "colour": "violet",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "drug_class",
      "href": "drug_class",
      "icon": "tag",
      "title": "Drug Classification",
      "desc": "Therapeutic class from structure",
      "long": "Predict the therapeutic class of a compound: anti-infective, antineoplastic, CNS, cardiovascular and more. Shown with ranked alternatives and a drug-likeness profile.",
      "category": "predict",
      "tags": [
        "AI model",
        "classification",
        "therapeutic class",
        "RoBERTa"
      ],
      "badge": "AI model",
      "colour": "blue",
      "tier": "free",
      "cost": "free",
      "agent": "classify_drug"
    },
    {
      "id": "combine",
      "href": "combine",
      "icon": "merge",
      "title": "Fragment Linking",
      "desc": "Merge fragments into drug-like leads",
      "long": "Link two fragments through short amine or ester bridges. Only candidates that pass Lipinski and QED filters are kept.",
      "category": "build",
      "tags": [
        "Chemistry",
        "linking",
        "fragments",
        "Lipinski",
        "QED"
      ],
      "badge": "Chemistry",
      "colour": "violet",
      "tier": "free",
      "cost": "free",
      "agent": "link_fragments"
    },
    {
      "id": "builder",
      "href": "builder",
      "icon": "atom",
      "title": "Molecule Builder",
      "desc": "Build in 3D, optimise with MMFF94",
      "long": "An Avogadro-style 3D builder. Click to grow molecules atom by atom, then relax them with the MMFF94 or UFF force fields and search for conformers.",
      "category": "build",
      "tags": [
        "Force field",
        "builder",
        "3D",
        "MMFF94",
        "conformers"
      ],
      "badge": "Force field",
      "colour": "cyan",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "docking",
      "href": "docking",
      "icon": "target",
      "title": "Docking",
      "desc": "Protein–ligand docking, cross-checked by a second engine",
      "long": "Load any PDB target, define a search box around the pocket, and dock ligands with AutoDock Vina. Inspect poses, affinities and hydrogen bonds. Tick the cross-check box and the same prepared receptor, ligand and box go to smina as well, and you get the distance between the two engines’ top poses: agreement means the pose does not rest on one scoring function, which is something a single score can never tell you. Paste one SMILES per line to screen a set instead: the receptor is prepared once, every ligand is docked into the same box, and the table ranks them by affinity with ligand efficiency beside it, because affinity alone favours the biggest molecule in a set and efficiency alone favours the smallest.",
      "category": "dock",
      "tags": [
        "Physics",
        "docking",
        "AutoDock Vina",
        "smina",
        "consensus",
        "screening",
        "batch",
        "poses",
        "affinity"
      ],
      "badge": "Physics",
      "colour": "green",
      "tier": "free",
      "cost": "docking",
      "agent": "dock"
    },
    {
      "id": "studio",
      "href": "studio",
      "icon": "helix",
      "title": "Structure Studio",
      "desc": "Explore chains, backbones, surfaces",
      "long": "A Chimera-style viewer. Isolate chains, show backbones and surfaces, colour by secondary structure or B-factor, and measure distances and angles.",
      "category": "analyze",
      "tags": [
        "Visualization",
        "structure",
        "chains",
        "surfaces",
        "PDB"
      ],
      "badge": "Visualization",
      "colour": "amber",
      "tier": "free",
      "cost": "free",
      "agent": "inspect_structure"
    },
    {
      "id": "admet",
      "href": "admet",
      "icon": "gauge",
      "title": "ADMET Profiler",
      "desc": "Absorption, solubility, drug-likeness, alerts",
      "long": "Profile absorption, water solubility, blood–brain barrier crossing, seven drug-likeness filters and PAINS/Brenk structural alerts. Every number cites the paper it comes from, and it screens up to 200 compounds at once.",
      "category": "analyze",
      "tags": [
        "Pharmacokinetics",
        "ADMET",
        "solubility",
        "PAINS",
        "drug-likeness"
      ],
      "badge": "Pharmacokinetics",
      "colour": "green",
      "tier": "free",
      "cost": "free",
      "agent": "admet_profile"
    },
    {
      "id": "models",
      "href": "models",
      "icon": "atom",
      "title": "Model Hub",
      "desc": "Hugging Face models, as runnable notebooks",
      "long": "Browse drug-discovery models on Hugging Face and generate a Colab-ready notebook wired to your own CSV, with SMILES validation, batching and export already written.",
      "category": "search",
      "tags": [
        "Notebooks",
        "Hugging Face",
        "models",
        "Colab"
      ],
      "badge": "Notebooks",
      "colour": "violet",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "alphafold",
      "href": "alphafold",
      "icon": "helix",
      "title": "AlphaFold Structures",
      "desc": "Predicted structures for 200M+ proteins",
      "long": "Look up any protein by gene name, protein name or UniProt accession and get its AlphaFold structure, coloured by per-residue confidence. The structure comes from the public database, so there is no GPU and no wait. The confidence bands are shown because a low-confidence loop is a guess, not a structure.",
      "category": "search",
      "tags": [
        "Structures",
        "AlphaFold",
        "UniProt",
        "pLDDT",
        "prediction"
      ],
      "badge": "Structures",
      "colour": "cyan",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "liabilities",
      "href": "liabilities",
      "icon": "alert",
      "title": "Liability Filters",
      "desc": "PAINS, Brenk and NIH alerts with the atoms highlighted",
      "long": "One red, amber or green verdict for a molecule, from the RDKit alert catalogs plus synthetic accessibility and QED. Every alert highlights the substructure that triggered it on the molecule, because an alert you cannot see is hard to act on.",
      "category": "analyze",
      "tags": [
        "Alerts",
        "PAINS",
        "Brenk",
        "NIH",
        "synthetic accessibility"
      ],
      "badge": "Alerts",
      "colour": "amber",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "prep",
      "href": "prep",
      "icon": "ruler",
      "title": "Structure Prep",
      "desc": "Salt stripping, charge and tautomer standardisation, format conversion",
      "long": "Clean a structure before anything else touches it: strip salts, neutralise charges, canonicalise the tautomer, then convert between SMILES, InChI, molblock, PDB and XYZ. Every step reports what it changed, so a standardiser cannot quietly drop the active component of a salt.",
      "category": "prepare",
      "tags": [
        "Standardise",
        "salts",
        "tautomers",
        "formats",
        "conversion"
      ],
      "badge": "Standardise",
      "colour": "violet",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "search",
      "href": "search",
      "icon": "search",
      "title": "Similarity Search",
      "desc": "Find molecules like this one, or containing this substructure",
      "long": "Morgan fingerprint similarity and SMARTS substructure search over a labelled set of 8,336 compounds with their therapeutic classes, so a hit tells you what the neighbour is used for. The set is small, and every response reports how many structures it actually searched.",
      "category": "search",
      "tags": [
        "Search",
        "Tanimoto",
        "fingerprints",
        "SMARTS",
        "substructure"
      ],
      "badge": "Search",
      "colour": "blue",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "conformers",
      "href": "conformers",
      "icon": "cube",
      "title": "Conformer Generator",
      "desc": "Generate, minimise and cluster conformers, export as SDF",
      "long": "ETKDG embedding followed by MMFF94 or UFF minimisation, then clustering by RMSD so the set holds distinct shapes, not fifty copies of one. Download it as SDF, or send the lowest-energy conformer straight into docking.",
      "category": "build",
      "tags": [
        "Conformers",
        "ETKDG",
        "MMFF94",
        "clustering",
        "SDF"
      ],
      "badge": "Conformers",
      "colour": "cyan",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "fragmentation",
      "href": "fragmentation",
      "icon": "split",
      "title": "Fragment Prediction",
      "desc": "Predict binding fragments with SmileBERTa",
      "long": "Give it a drug-like molecule and SmileBERTa predicts the fragment most relevant to binding. You get Rule-of-Three checks, a 3D conformer and a side-by-side property comparison. Its scaffold-split benchmark is weak and the benchmark page says so.",
      "category": "predict",
      "tags": [
        "AI model",
        "fragments",
        "RoBERTa",
        "Rule of Three"
      ],
      "badge": "AI model",
      "colour": "blue",
      "tier": "free",
      "cost": "free",
      "agent": "predict_fragment"
    },
    {
      "id": "matched_pairs",
      "href": "matched-pairs",
      "icon": "split",
      "title": "Matched Molecular Pairs",
      "desc": "Analogues that differ by one change, and what it moved",
      "long": "Find the molecules in the reference set that share a core with yours and differ in exactly one substituent, then see how that single change moved weight, logP, polar surface area and hydrogen bonding. This is how a medicinal chemist actually reasons. The property changes are computed from structure: there is no measured activity data here, so no activity change is reported.",
      "category": "analyze",
      "tags": [
        "Analogues",
        "MMP",
        "SAR",
        "transforms",
        "medicinal chemistry"
      ],
      "badge": "Analogues",
      "colour": "violet",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "scaffolds",
      "href": "scaffolds",
      "icon": "layers",
      "title": "Scaffold Analysis",
      "desc": "Bemis-Murcko decomposition and R-group tables over a set",
      "long": "Paste a list of molecules and see the ring systems underneath them: which scaffolds repeat, which appear once, and which differ only by a ring heteroatom. Decompose a series against a core to get the R-group table. Molecules with no ring system have no Murcko scaffold, so they are counted on their own line.",
      "category": "analyze",
      "tags": [
        "Scaffolds",
        "Bemis-Murcko",
        "R-groups",
        "series",
        "clustering"
      ],
      "badge": "Scaffolds",
      "colour": "cyan",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "targets",
      "href": "targets",
      "icon": "search",
      "title": "Target Lookup",
      "desc": "Known actives, measured affinities and sequences for a target",
      "long": "Search ChEMBL for a target and read the potencies actually reported against it in the literature, each with its assay, plus the drugs annotated to it. Fetch the UniProt sequence and its features, and align two sequences to see how much they share. These are the only measured affinities on this platform; everything else here is computed.",
      "category": "search",
      "tags": [
        "ChEMBL",
        "UniProt",
        "affinities",
        "sequences",
        "targets"
      ],
      "badge": "ChEMBL",
      "colour": "amber",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "compounds",
      "href": "compounds",
      "icon": "search",
      "title": "Compound Lookup",
      "desc": "A drug name, CAS number or InChIKey to a structure",
      "long": "Type a drug name, a CAS number or an InChIKey and get the structure, the formula, PubChem's computed properties and the synonym list. This is the step that comes before every other tool here: everything on this platform wants SMILES, and a chemist starts with a name.",
      "category": "search",
      "tags": [
        "PubChem",
        "name to structure",
        "CAS",
        "InChIKey",
        "synonyms"
      ],
      "badge": "PubChem",
      "colour": "cyan",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "literature",
      "href": "literature",
      "icon": "book",
      "title": "Literature Search",
      "desc": "Papers and preprints, with abstracts, for any target or drug",
      "long": "Search Europe PMC for the published work on a target, a compound or a method, with abstracts in the result and preprints included. Ranked by citation count, which measures attention and not quality, so preprint and open-access status are shown next to every hit.",
      "category": "search",
      "tags": [
        "Europe PMC",
        "papers",
        "abstracts",
        "preprints",
        "citations"
      ],
      "badge": "Europe PMC",
      "colour": "amber",
      "tier": "free",
      "cost": "free",
      "agent": "search_papers"
    },
    {
      "id": "trials",
      "href": "trials",
      "icon": "activity",
      "title": "Clinical Trials",
      "desc": "What has actually been tried in humans, and how it went",
      "long": "Interventional trials matching a drug, a target or a condition, with phase, status, enrolment and sponsor. Everything else on this platform is a prediction; this is the record of what happened when somebody dosed people. Registration is not success, and most compounds that reach phase I never reach a label.",
      "category": "search",
      "tags": [
        "ClinicalTrials.gov",
        "phases",
        "sponsors",
        "evidence"
      ],
      "badge": "ClinicalTrials.gov",
      "colour": "violet",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "disease_targets",
      "href": "disease-targets",
      "icon": "helix",
      "title": "Target Validation",
      "desc": "Which diseases a target is tied to, and on what evidence",
      "long": "Open Targets associations for a gene, broken down by the kind of evidence behind each one: genetic association, known drugs, somatic mutations, pathways, expression, text mining. This is the question that belongs before any docking run: not whether you can bind a protein, but whether binding it helps anyone. The evidence breakdown matters more than the score it adds up to: a target held up only by text mining is marked as such, because a much-discussed protein accumulates score without any causal evidence behind it.",
      "category": "search",
      "tags": [
        "Open Targets",
        "genetics",
        "disease",
        "evidence",
        "validation"
      ],
      "badge": "Open Targets",
      "colour": "emerald",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "domains",
      "href": "domains",
      "icon": "layers",
      "title": "Protein Domains",
      "desc": "The domains and families annotated on a protein",
      "long": "InterPro domains, families and superfamilies for a UniProt entry, with residue boundaries. A protein is not one thing: EGFR is a ligand-binding region, a transmembrane helix and a kinase domain, and a small molecule targets one of those, not the protein. \"82% identical\" means nothing until you say over which domain.",
      "category": "analyze",
      "tags": [
        "InterPro",
        "Pfam",
        "domains",
        "families",
        "boundaries"
      ],
      "badge": "InterPro",
      "colour": "cyan",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "structures",
      "href": "structures",
      "icon": "cube",
      "title": "Structure Finder",
      "desc": "Which experimental structures exist, and what is bound in them",
      "long": "Every experimental PDB structure mapped to a UniProt accession, sorted by resolution, with the ligands actually bound in each one. Docking into a predicted model when a crystal structure exists is a self-inflicted wound, and a structure with a drug-like ligand already in the pocket is the best starting point there is: the pocket is in a conformation known to accommodate something, and the ligand defines the box.",
      "category": "prepare",
      "tags": [
        "RCSB",
        "PDB",
        "resolution",
        "ligands",
        "crystal"
      ],
      "badge": "RCSB",
      "colour": "blue",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "tautomers",
      "href": "tautomers",
      "icon": "refresh",
      "title": "Tautomer Explorer",
      "desc": "The forms your molecule can take, and which to dock",
      "long": "Enumerate a molecule's tautomers and see which hydrogen-bond donors and acceptors each one presents. The same compound on paper is different molecules to a docking program: 2-hydroxypyridine and 2-pyridone offer opposite donors to the same pocket, and the form a chemist draws is frequently not the one that predominates. A docking result is only as good as the tautomer handed to it.",
      "category": "prepare",
      "tags": [
        "tautomers",
        "preparation",
        "donors",
        "docking input"
      ],
      "badge": "tautomers",
      "colour": "blue",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "reactions",
      "href": "reactions",
      "icon": "merge",
      "title": "Reaction Enumerator",
      "desc": "Apply a real reaction and see what it would give",
      "long": "Run amide couplings, Suzuki couplings, reductive aminations, sulfonamide formation, ester hydrolysis and nitro reduction over your starting materials, or supply your own reaction SMARTS. This is how an analogue series gets built by hand. It is enumeration, not synthesis planning: it says what the transformation would give, not whether it works or what the yield would be.",
      "category": "build",
      "tags": [
        "reactions",
        "SMARTS",
        "analogues",
        "enumeration",
        "series"
      ],
      "badge": "reactions",
      "colour": "violet",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "synthesis",
      "href": "synthesis",
      "icon": "gauge",
      "title": "Synthesisability",
      "desc": "How hard this will be to make, with the published basis",
      "long": "Synthetic accessibility (Ertl & Schuffenhauer 2009) and natural-product likeness (Ertl, Roggo & Schuffenhauer 2008), with the ring, stereocentre and sp3 counts behind them. Both are fragment-frequency statistics against a reference set: they say how usual a molecule looks, not whether a route to it exists. No route is proposed and no yield is predicted.",
      "category": "analyze",
      "tags": [
        "SA score",
        "NP likeness",
        "complexity",
        "make it"
      ],
      "badge": "SA score",
      "colour": "amber",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "overlay",
      "href": "overlay",
      "icon": "layers",
      "title": "Shape Overlay",
      "desc": "Overlay two molecules in 3D, even with nothing in common",
      "long": "Open3DAlign overlays one molecule on another by MMFF94 atom type, so it works on molecules that share no scaffold at all. That is the scaffold-hopping question: a fingerprint says two compounds are unrelated, an overlay says whether they could still bind the same pocket the same way.",
      "category": "analyze",
      "tags": [
        "Open3DAlign",
        "shape",
        "scaffold hop",
        "3D",
        "overlay"
      ],
      "badge": "Open3DAlign",
      "colour": "emerald",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "isosteres",
      "href": "isosteres",
      "icon": "split",
      "title": "Bioisostere Finder",
      "desc": "Literature replacements for the groups in your molecule",
      "long": "Finds the groups in your structure that have well-attested bioisosteric replacements: carboxylic acids, amides, ethers, aryl rings, CF3 and nitro. Each replacement comes with the reason a chemist reaches for it and the paper it comes from. Nothing is suggested for a group that is not present in what you drew, so an empty result means your molecule has none of the patterns this knows about.",
      "category": "build",
      "tags": [
        "bioisosteres",
        "replacements",
        "medchem",
        "cited"
      ],
      "badge": "bioisosteres",
      "colour": "cyan",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "pockets",
      "href": "pockets",
      "icon": "target",
      "title": "Pocket Finder",
      "desc": "Where the binding sites are, and which are worth docking into",
      "long": "fpocket's alpha-sphere detection over a structure, ranked by druggability, with the centre and box size for each pocket and the residues lining it. Measured on three structures with the ligand stripped, the top-ranked pocket's box fully contained the real ligand in one case of three: on trypsin the correct cavity was found to within 0.4 angstrom and ranked second. Work down the ranked list, and check the lining residues against what you expect.",
      "category": "prepare",
      "tags": [
        "fpocket",
        "binding site",
        "druggability",
        "box",
        "cavity"
      ],
      "badge": "fpocket",
      "colour": "blue",
      "tier": "free",
      "cost": "free",
      "agent": null
    },
    {
      "id": "interactions",
      "href": "interactions",
      "icon": "link",
      "title": "Interaction Fingerprint",
      "desc": "Which residues a pose touches, and how two poses differ",
      "long": "Turn a docked pose into the set of residue contacts it makes (hydrogen bonds, hydrophobic contact, aromatic stacking) and compare two poses residue by residue. Give it a second pose and both fingerprints are built over the same residue list, so the bits line up and you get a Tanimoto plus the residues each pose touches alone. Two poses can score within a tenth of a kcal of each other while sitting in different parts of the pocket, and the score alone will never tell you that.",
      "category": "analyze",
      "tags": [
        "interactions",
        "contacts",
        "poses",
        "comparison"
      ],
      "badge": "interactions",
      "colour": "violet",
      "tier": "free",
      "cost": "free",
      "agent": null
    }
  ];
  const LEARN = [
    {
      "href": "learn-pharmacophore",
      "icon": "target",
      "title": "Pharmacophores from crystal contacts",
      "desc": "Measured interactions, pocket conditioning, and the baseline that bounds the task"
    },
    {
      "href": "learn-fragmentation",
      "icon": "split",
      "title": "How fragmentation works",
      "desc": "Tokenizers, transformers, decoding"
    },
    {
      "href": "learn-classification",
      "icon": "tag",
      "title": "How classification works",
      "desc": "From SMILES to therapeutic class"
    },
    {
      "href": "learn-docking",
      "icon": "target",
      "title": "Docking and scoring",
      "desc": "Search boxes, Vina scoring, poses"
    },
    {
      "href": "learn-forcefields",
      "icon": "activity",
      "title": "Force fields",
      "desc": "MMFF94, UFF and energy minimisation"
    },
    {
      "href": "benchmark",
      "icon": "gauge",
      "title": "Model benchmark",
      "desc": "Scaffold-split numbers for both models, good and bad"
    }
  ];
  // The count, so no headline, nav label or pricing row types it in.
  const TOOL_COUNT = 30;
  const TOOL_COUNT_WORD = "30";
  const AGENT_SKILLS = [
    "Drug Classification",
    "Fragment Linking",
    "Docking",
    "Structure Studio",
    "ADMET Profiler",
    "Fragment Prediction",
    "Literature Search",
    "Properties",
    "Literature"
  ];
  const TOOL_CATEGORIES = [
    "predict",
    "dock",
    "build",
    "analyze",
    "search",
    "prepare"
  ];
  // Accelerator wording, fixed. It names a cohort and a centre; it does
  // not claim investment, funding or endorsement, and must not be reworded.
  const BACKERS = [
    {
      "name": "Techstars",
      "style": "dark"
    },
    {
      "name": "Emory Hatchery Center for Innovation",
      "style": "light"
    }
  ];
  const BACKERS_LINE = "Backed by Techstars Emory Founder Catalyst and the Emory Hatchery Center for Innovation.";
  const PROGRAM = {
    "name": "Techstars Emory Founder Catalyst",
    "window": "January to April 2027",
    "demo_day": "Demo Day in late April 2027"
  };
  // Plans, baked in so /pricing renders instantly. The API adds only
  // what can be bought; it never supplies a number this does not have.
  const TIERS = {
    "free": {
      "name": "Free",
      "price_monthly": 0.0,
      "price_yearly": 0.0,
      "seats": 1,
      "bert_messages_per_month": 10,
      "large_model_messages_per_month": 0,
      "docking_jobs_per_month": 5,
      "docking_exhaustiveness": 8,
      "ligands_per_batch": 1,
      "prediction_tools_per_day": 50,
      "saved_sessions": 3,
      "conversations": 3,
      "saved_prompts": 3,
      "storage_mb": 100,
      "api_calls_per_month": 0,
      "docking_queue": "standard"
    },
    "researcher": {
      "name": "Researcher",
      "price_monthly": 9.0,
      "price_yearly": 90.0,
      "seats": 1,
      "bert_messages_per_month": 120,
      "large_model_messages_per_month": 15,
      "docking_jobs_per_month": 100,
      "docking_exhaustiveness": 32,
      "ligands_per_batch": 10,
      "prediction_tools_per_day": 1000,
      "saved_sessions": null,
      "conversations": null,
      "saved_prompts": 25,
      "storage_mb": 2048,
      "api_calls_per_month": 500,
      "docking_queue": "priority"
    },
    "lab": {
      "name": "Lab",
      "price_monthly": 79.0,
      "price_yearly": 790.0,
      "seats": 10,
      "bert_messages_per_month": 1200,
      "large_model_messages_per_month": 150,
      "docking_jobs_per_month": 1000,
      "docking_exhaustiveness": 32,
      "ligands_per_batch": 100,
      "prediction_tools_per_day": 1000,
      "saved_sessions": null,
      "conversations": null,
      "saved_prompts": null,
      "storage_mb": 20480,
      "api_calls_per_month": 5000,
      "docking_queue": "priority"
    }
  };
  const PACKS = {
    "bert_100": {
      "label": "100 extra Bert messages",
      "price": 5.0,
      "messages": 100
    },
    "docking_100": {
      "label": "100 extra docking jobs",
      "price": 5.0,
      "jobs": 100
    }
  };
  const LINKS = {
    "github": "https://github.com/NisargRhino/SmileBERTa-portal",
    "huggingface": "https://huggingface.co/NisargRhino",
    "linkedin": "https://www.linkedin.com/in/nisarg-shah-6b1772317/",
    "email": "nisarg.shah@emory.edu"
  };
  /* ── END GENERATED REGISTRY ─────────────────────────────────────────────── */

  // ── HTML helpers ──────────────────────────────────────────────────────────
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toFixed(d));
  function h(html) { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; }
  function debounce(fn, ms = 250) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
  function param(name) { return new URLSearchParams(location.search).get(name); }

  // ── Auth ──────────────────────────────────────────────────────────────────
  const auth = {
    token: () => store.get('auth_token'),
    username: () => store.get('auth_username'),
    loggedIn: () => !!store.get('auth_token'),
    isAdmin: () => store.get('auth_admin') === '1',
    set(token, username, isAdmin) { store.set('auth_token', token); store.set('auth_username', username); store.set('auth_admin', isAdmin ? '1' : '0'); },
    clear() { store.del('auth_token'); store.del('auth_username'); store.del('auth_admin'); },
    async signOut() {
      const t = auth.token();
      if (t) fetch(API + '/logout', { method: 'POST', headers: { Authorization: 'Bearer ' + t } }).catch(() => {});
      auth.clear();
      location.href = './';
    },
    loginUrl() { return 'login?next=' + encodeURIComponent(location.pathname.split('/').pop() + location.search); },
  };

  // A stable random id for this browser, so that everyone behind a shared
  // university NAT gets their own docking rate-limit bucket instead of all
  // twenty of them sharing one. It identifies a browser, not a person: it
  // carries no personal data and is never linked to an account.
  function clientId() {
    let id = store.get('sb_client_id');
    if (!id || !/^[A-Za-z0-9_-]{8,64}$/.test(id)) {
      const buf = new Uint8Array(12);
      (window.crypto || {}).getRandomValues
        ? window.crypto.getRandomValues(buf)
        : buf.forEach((_, i) => { buf[i] = Math.floor(Math.random() * 256); });
      id = Array.from(buf, (b) => b.toString(16).padStart(2, '0')).join('');
      store.set('sb_client_id', id);
    }
    return id;
  }

  // ── API client ────────────────────────────────────────────────────────────
  async function api(path, opts = {}) {
    // `retries`: extra attempts after a timeout or network failure. Only for requests
    // that are safe to repeat — Render sometimes routes a connection to a dead path
    // that never answers, and a fresh attempt usually lands on the working one.
    const { method = opts.body ? 'POST' : 'GET', body, timeout = 120000, retries = 0, raw = false, auth: useAuth = true, base = API } = opts;
    const headers = { 'X-SmileBERTa-Client': clientId() };
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    if (useAuth && auth.token()) headers.Authorization = 'Bearer ' + auth.token();
    let res;
    for (let attempt = 0; ; attempt++) {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), timeout);
      try {
        res = await fetch(base + path, { method, headers, body: body !== undefined ? JSON.stringify(body) : undefined, signal: ctrl.signal });
        clearTimeout(timer);
        break;
      } catch (e) {
        clearTimeout(timer);
        if (attempt < retries) continue;
        if (e.name === 'AbortError') throw new Error('The request timed out. The server may be waking up, so please try again.');
        throw new Error('Could not reach the SmileBERTa API. It may be waking up (free hosting sleeps when idle). Retry in a moment.');
      }
    }
    if (res.status === 401 && auth.loggedIn() && path !== '/login') {
      auth.clear();
      renderNav.refresh && renderNav.refresh();
    }
    if (raw) { if (!res.ok) throw new Error('Request failed (' + res.status + ')'); return res; }
    let data = null;
    try { data = await res.json(); } catch (e) { /* non-JSON */ }
    if (!res.ok || (data && data.success === false && data.error)) {
      const error = new Error((data && data.error) || `Request failed (${res.status})`);
      // A limit is not a generic failure. Carry the payload so the caller can
      // name the limit, say when it resets, and offer the way out.
      if (res.status === 429 && data && data.code === 'limit') {
        error.limit = data;
        error.status = 429;
      } else if (data && data.code) {
        error.code = data.code;
        error.status = res.status;
      }
      throw error;
    }
    return data;
  }

  // ── Hitting a cap (Phase 4.5) ─────────────────────────────────────────────
  // The highest-converting surface on the site is the moment somebody runs
  // out, so it names the limit, says when it resets, and offers both ways
  // forward rather than showing a generic error.
  function limitReached(payload) {
    if (!payload) return false;
    const resets = payload.resets_at
      ? new Date(payload.resets_at).toLocaleDateString(undefined,
          { month: 'short', day: 'numeric' })
      : null;
    const up = payload.upgrade;
    const pack = payload.overage;
    const actions = [{ label: 'Close', value: false }];
    if (pack) actions.push({ label: `${pack.label} for $${pack.price}`, value: 'overage' });
    if (up) actions.push({ label: `Upgrade to ${up.name}`, value: 'upgrade', primary: true });

    const lines = [`<p class="text-2" style="margin:0 0 10px">${esc(payload.error)}</p>`];
    if (payload.limit != null) {
      lines.push(`<p class="muted" style="font-size:.85rem;margin:0 0 10px">`
        + `Your ${esc(payload.plan_name || payload.plan || 'current')} plan includes `
        + `<b>${payload.limit}</b>.${resets ? ` This resets on <b>${esc(resets)}</b>.` : ''}</p>`);
    }
    if (up && up.gives != null) {
      lines.push(`<p class="muted" style="font-size:.85rem;margin:0">`
        + `<b>${esc(up.name)}</b> is $${up.price_monthly}/month and includes `
        + `<b>${up.gives}</b>.</p>`);
    }
    return modal({ title: 'You have reached a limit', body: lines.join(''), actions })
      .then((choice) => {
        if (choice === 'upgrade') location.href = 'pricing';
        else if (choice === 'overage') location.href = 'pricing#overage';
        return choice;
      });
  }

  // ── Usage meter (Phase 4.5) ───────────────────────────────────────────────
  // What is left, per resource, with days until it resets. Cached briefly so
  // opening the account menu does not hit the API every time.
  let _usage = { at: 0, data: null };

  async function usageSummary(force) {
    if (!force && _usage.data && Date.now() - _usage.at < 30000) return _usage.data;
    const data = await api('/usage');
    _usage = { at: Date.now(), data };
    return data;
  }

  const RESOURCE_LABELS = {
    bert_messages: 'Bert messages',
    large_model_messages: 'Max-model messages',
    docking_jobs: 'Docking jobs',
    prediction_tools: 'Prediction tools',
    api_calls: 'API calls',
  };

  function usageMeterHtml(data) {
    if (!data) return '';
    const rows = Object.entries(data.resources || {}).map(([key, r]) => {
      if (r.limit == null) return '';
      const total = r.total || r.limit;
      // A row whose whole allowance is zero is not a limit someone is close
      // to, it is a feature they do not have. "API calls 0 / 0" read as a
      // quota already spent, and the public API it refers to does not exist
      // yet (see UNBUILT in config/pricing.py), so the account menu was
      // advertising the one thing the pricing page is careful not to sell.
      if (!total) return '';
      const pct = Math.min(100, Math.round((r.used || 0) / total * 100));
      const colour = pct >= 100 ? '#fca5a5' : (pct >= 80 ? '#fbbf24' : 'var(--cyan)');
      return `<div class="usage-row">
        <div class="usage-top"><span>${esc(RESOURCE_LABELS[key] || key)}</span>
          <span class="mono">${r.used ?? '?'} / ${total}</span></div>
        <div class="usage-bar"><i style="width:${pct}%;background:${colour}"></i></div>
      </div>`;
    }).join('');
    if (!rows) return '';
    const when = data.period_end
      ? new Date(data.period_end).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
      : null;
    return `<div class="usage-meter">
      <div class="usage-head">${esc(data.name || 'Free')} plan${data.pooled ? ' · shared' : ''}</div>
      ${rows}
      ${when ? `<div class="usage-foot">Resets ${esc(when)}</div>` : ''}
    </div>`;
  }

  // Shown wherever a tool reports an error, so no page has to special-case it.
  function reportError(e) {
    if (e && e.limit) return limitReached(e.limit);
    toast((e && e.message) || 'Something went wrong', 'error');
    return Promise.resolve(false);
  }

  // ── API status pill (handles Render cold starts) ──────────────────────────
  const status = { state: 'unknown', health: null, listeners: [] };
  function setStatus(state, health) {
    status.state = state; if (health) status.health = health;
    $$('.api-pill').forEach((el) => {
      el.className = 'api-pill ' + state;
      el.querySelector('.api-label').textContent = { ok: 'API online', waking: 'Waking server…', down: 'API offline', unknown: 'Connecting…' }[state];
    });
    status.listeners.forEach((fn) => fn(state, status.health));
  }
  async function pingHealth() {
    const slow = setTimeout(() => status.state !== 'ok' && setStatus('waking'), 1800);
    for (let attempt = 0; attempt < 12; attempt++) {
      try {
        // Time-limit each check: a connection that hangs would otherwise leave the
        // pill on "Waking server…" long after the server is up.
        const r = await fetch(API + '/health', { cache: 'no-store', signal: AbortSignal.timeout(15000) });
        if (r.ok) { clearTimeout(slow); setStatus('ok', await r.json()); return; }
      } catch (e) { /* retry */ }
      setStatus('waking');
      await sleep(5000);
    }
    clearTimeout(slow);
    setStatus('down');
  }
  function onStatus(fn) { status.listeners.push(fn); if (status.state !== 'unknown') fn(status.state, status.health); }

  // ── Layout ────────────────────────────────────────────────────────────────
  function menuItems(list) {
    return list.map((t) => `<a href="${t.href}"><span class="mi-icon">${icon(t.icon)}</span><span><span class="mi-title">${t.title}</span><span class="mi-desc">${t.desc}</span></span></a>`).join('');
  }
  function renderNav() {
    const host = document.getElementById('site-nav');
    if (!host) return;
    const page = location.pathname.split('/').pop() || 'index';
    const user = auth.username();
    host.outerHTML = `
    <nav class="nav" id="site-nav"><div class="container container-wide nav-inner">
      <a class="brand" href="./" aria-label="SmileBERTa home">${LOGO}<span>Smile<b>BERT</b>a</span></a>
      <div class="nav-links">
        <div class="nav-drop nav-drop-tools" data-drop><button type="button" aria-haspopup="true">Tools ${icon('chevron')}</button><div class="nav-menu nav-menu-tools">
          <div class="menu-search">${icon('search')}<input type="search" placeholder="Search ${TOOLS.length} tools…" aria-label="Search tools" data-tool-filter autocomplete="off"></div>
          <div class="menu-scroll" data-tool-list>${menuItems(TOOLS)}<p class="menu-empty" data-tool-empty hidden>No tool matches that. <a href="tools">Browse all ${TOOLS.length}</a>.</p></div>
          <a class="menu-foot" href="tools"><span class="mi-icon">${icon('grid')}</span><span><span class="mi-title">All ${TOOLS.length} tools</span><span class="mi-desc">Search and filter every tool</span></span></a></div></div>
        <div class="nav-drop" data-drop><button type="button" aria-haspopup="true">Academy ${icon('chevron')}</button><div class="nav-menu"><a class="mi-lead" href="academy"><span class="mi-icon">${icon('cap')}</span><span><span class="mi-title">SmileBERTa Academy</span><span class="mi-desc">Every guide, quiz and course in one place</span></span></a>${menuItems(LEARN)}<a class="menu-foot" href="academy#courses"><span class="mi-icon">${icon('trophy')}</span><span><span class="mi-title">All courses and progress</span><span class="mi-desc">Track what you have finished</span></span></a></div></div>
        <a class="nav-link nav-bert ${page === 'bert' ? 'active' : ''}" href="bert">${icon('sparkles')} Bert</a>
        <a class="nav-link ${page === 'workspace' ? 'active' : ''}" href="workspace">Workspace</a>
        <a class="nav-link ${page === 'library' ? 'active' : ''}" href="library">Library</a>
        <a class="nav-link ${page === 'pricing' ? 'active' : ''}" href="pricing">Pricing</a>
        <a class="nav-link ${page === 'for-labs' ? 'active' : ''}" href="for-labs">For labs</a>
        <a class="nav-link ${page === 'about' || page === 'about-press' ? 'active' : ''}" href="about">About</a>
      </div>
      <div class="nav-right">
        <span class="api-pill unknown" title="${esc(API)}"><span class="api-dot"></span><span class="api-label">Connecting…</span></span>
        ${user
          ? `<div class="user-menu nav-drop" data-drop><button type="button" class="avatar" aria-label="Account">${esc(user[0].toUpperCase())}</button>
              <div class="nav-menu"><div style="padding:10px 12px 6px"><div class="muted" style="font-size:.74rem">Signed in as</div><div style="font-weight:600">${esc(user)}</div></div>
              <a href="workspace"><span class="mi-icon">${icon('folder')}</span><span><span class="mi-title">My workspace</span><span class="mi-desc">Saved molecules, runs and structures</span></span></a>
              <a href="library"><span class="mi-icon">${icon('book')}</span><span><span class="mi-title">Library</span><span class="mi-desc">Conversations, prompts and projects</span></span></a>
              <a href="academy"><span class="mi-icon">${icon('cap')}</span><span><span class="mi-title">My Academy</span><span class="mi-desc">Courses, progress and certificates</span></span></a>
              <a href="org"><span class="mi-icon">${icon('users')}</span><span><span class="mi-title">Your lab</span><span class="mi-desc">Seats, invites and group progress</span></span></a>
              <a href="api"><span class="mi-icon">${icon('cpu')}</span><span><span class="mi-title">API keys</span><span class="mi-desc">Call the tools from a script</span></span></a>
              ${auth.isAdmin() ? `<a href="admin"><span class="mi-icon">${icon('lock')}</span><span><span class="mi-title">Admin dashboard</span><span class="mi-desc">Users, activity and server health</span></span></a>
              <a href="metrics"><span class="mi-icon">${icon('activity')}</span><span><span class="mi-title">Business metrics</span><span class="mi-desc">Signups, MRR, churn and unit economics</span></span></a>` : ''}
              <a href="#" data-signout><span class="mi-icon">${icon('logout')}</span><span><span class="mi-title">Sign out</span></span></a>
              <div data-usage-meter></div></div></div>`
          : `<a class="btn btn-ghost btn-sm" href="${auth.loginUrl()}">Sign in</a><a class="btn btn-primary btn-sm" href="login?mode=register">Get started</a>`}
        <button class="nav-burger" type="button" aria-label="Menu">${icon('menu')}</button>
      </div>
    </div></nav>
    <div class="mobile-menu" id="mobile-menu">
      <h6>Agent</h6><a href="bert">Ask Bert</a>
      <h6>Tools</h6>${TOOLS.map((t) => `<a href="${t.href}">${t.title}</a>`).join('')}
      <h6>Academy</h6><a href="academy">SmileBERTa Academy</a>${LEARN.map((t) => `<a href="${t.href}">${t.title}</a>`).join('')}
      <h6>Account</h6><a href="workspace">Workspace</a><a href="library">Library</a><a href="pricing">Pricing</a><a href="org">Your lab</a><a href="api">API</a><a href="for-labs">For labs</a><a href="about">About</a><a href="credits">Credits &amp; citations</a>${auth.isAdmin() ? '<a href="admin">Admin dashboard</a><a href="metrics">Business metrics</a>' : ''}${user ? '<a href="#" data-signout>Sign out</a>' : '<a href="login">Sign in</a>'}
    </div>`;
    const canHover = () => matchMedia('(hover: hover)').matches;
    $$('#site-nav [data-drop]').forEach((d) => {
      const btn = d.querySelector('button');
      const hoverMenu = !d.classList.contains('user-menu');
      let closeTimer = null;
      const open = () => { clearTimeout(closeTimer); $$('[data-drop]').forEach((x) => x !== d && x.classList.remove('open')); d.classList.add('open'); };
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        // With hover menus the click should never close what hovering just opened.
        if (hoverMenu && canHover()) { open(); return; }
        if (d.classList.contains('open')) d.classList.remove('open'); else open();
      });
      d.querySelector('.nav-menu').addEventListener('click', (e) => e.stopPropagation());
      if (hoverMenu) {
        d.addEventListener('mouseenter', () => { if (canHover()) open(); });
        d.addEventListener('mouseleave', () => { if (canHover()) { clearTimeout(closeTimer); closeTimer = setTimeout(() => d.classList.remove('open'), 250); } });
      }
    });
    document.addEventListener('click', () => $$('[data-drop]').forEach((x) => x.classList.remove('open')));
    $$('[data-signout]').forEach((a) => a.addEventListener('click', (e) => { e.preventDefault(); auth.signOut(); }));
    wireToolFilter();

    // The meter loads when the account menu is first opened. Doing it on
    // every page load would be a request nobody asked for.
    $$('.user-menu [aria-label="Account"]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const host = $('[data-usage-meter]');
        if (!host || host.dataset.loaded) return;
        host.dataset.loaded = '1';
        try { host.innerHTML = usageMeterHtml(await usageSummary()); }
        catch (e) { host.dataset.loaded = ''; }
      });
    });
    const burger = $('.nav-burger');
    burger && burger.addEventListener('click', () => $('#mobile-menu').classList.toggle('open'));
    setStatus(status.state);
  }
  renderNav.refresh = renderNav;

  // ── Tool search inside the Tools menu ─────────────────────────────────────
  // The menu lists every tool, and once the registry passed about a dozen the
  // list grew taller than the viewport, so the last entries were simply off
  // the bottom of the screen with no way to reach them. The menu now scrolls
  // and filters: typing narrows the list, Enter opens the first match, and
  // Escape clears. Matching covers the title, the one-line description and the
  // registry's tags, so "pocket", "pdb" or "admet" all find something even
  // when the word is not in the tool's name.
  function wireToolFilter() {
    const input = $('[data-tool-filter]');
    const list = $('[data-tool-list]');
    if (!input || !list) return;
    const rows = Array.from(list.querySelectorAll('a'));
    const empty = $('[data-tool-empty]');
    // Build the haystacks once, in tiers. TOOLS carries the tags; the
    // rendered row does not, so pair them by position rather than re-reading
    // the DOM on every keystroke.
    //
    // Matching the long description as well as the name is what makes
    // "pocket" or "pdb" find anything at all, but it has to be ranked below a
    // name match or the tool actually called Pocket Finder sorts underneath
    // four tools that merely mention pockets in a paragraph, which is what
    // the first version did.
    const hay = rows.map((row, i) => {
      const t = TOOLS[i] || {};
      return {
        name: [t.title, (t.tags || []).join(' ')].filter(Boolean).join(' ').toLowerCase(),
        near: [t.desc, t.category].filter(Boolean).join(' ').toLowerCase(),
        far: (t.long || '').toLowerCase(),
      };
    });
    const originalOrder = rows.slice();
    const apply = () => {
      const q = input.value.trim().toLowerCase();
      let shown = 0;
      const ranked = [];
      rows.forEach((row, i) => {
        const h = hay[i];
        // 0 best. A name or tag hit beats the one-liner, which beats the
        // paragraph.
        const rank = !q ? 0
          : h.name.includes(q) ? 0
          : h.near.includes(q) ? 1
          : h.far.includes(q) ? 2
          : -1;
        const hit = rank >= 0;
        row.hidden = !hit;
        if (hit) { shown += 1; ranked.push({ row, rank, i }); }
      });
      if (q) {
        // Stable within a tier, so the registry's own order survives.
        ranked.sort((a, b) => a.rank - b.rank || a.i - b.i);
        ranked.forEach(({ row }) => list.appendChild(row));
      } else {
        originalOrder.forEach((row) => list.appendChild(row));
      }
      if (empty) {
        empty.hidden = shown !== 0;
        // The empty note is a child of the list and would otherwise be
        // shuffled to the top by the reordering above.
        list.appendChild(empty);
      }
    };
    input.addEventListener('input', apply);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') { input.value = ''; apply(); input.blur(); return; }
      if (e.key !== 'Enter') return;
      const first = rows.find((r) => !r.hidden);
      if (first) location.href = first.getAttribute('href');
    });
    // Opening the menu with a pointer should land the caret in the box, but
    // only where there is a keyboard worth landing it in: on a phone this
    // would throw up the on-screen keyboard over the very list it filters.
    const drop = input.closest('[data-drop]');
    if (drop) {
      drop.addEventListener('mouseenter', () => {
        if (matchMedia('(hover: hover)').matches && window.innerWidth > 900) input.focus();
      });
    }
  }

  // ── Backers strip ─────────────────────────────────────────────────────────
  // Text pills, deliberately. The wording names an accelerator cohort and a
  // centre and claims nothing more; a mentor who reads an overclaim discounts
  // everything else on the page. No third-party logos are reproduced.
  function backersStrip(opts) {
    const o = opts || {};
    const pills = BACKERS.map((b) =>
      `<span class="backer-pill ${b.style === 'dark' ? 'dark' : 'light'}">${esc(b.name)}</span>`).join('');
    const line = o.line === false ? '' : `<span class="backer-line">${esc(BACKERS_LINE)}</span>`;
    return `<div class="backers ${o.compact ? 'compact' : ''}">${line}<span class="backer-pills">${pills}</span></div>`;
  }

  function renderBackers() {
    $$('[data-backers]').forEach((el) => {
      el.innerHTML = backersStrip({
        compact: el.dataset.backers === 'compact',
        line: el.dataset.backersLine !== 'off',
      });
    });
  }

  function renderFooter() {
    const host = document.getElementById('site-footer');
    if (!host) return;
    host.outerHTML = `<footer class="footer"><div class="container">
      <div class="footer-grid">
        <div><a class="brand" href="./">${LOGO}<span>Smile<b>BERT</b>a</span></a>
          <p class="muted" style="margin-top:14px;max-width:320px;font-size:.88rem">Open, AI-powered drug discovery tools: transformer models, physics-based docking and interactive 3D chemistry in the browser.</p></div>
        <div><h6>Tools</h6>${TOOLS.map((t) => `<a href="${t.href}">${t.title}</a>`).join('')}</div>
        <div><h6>Learn</h6>${LEARN.map((t) => `<a href="${t.href}">${t.title}</a>`).join('')}</div>
        <div><h6>Platform</h6><a href="bert">Ask Bert</a><a href="workspace">Workspace</a><a href="library">Library</a><a href="org">Your lab</a><a href="api">API</a><a href="tools">All tools</a><a href="academy">Academy</a><a href="for-labs">For labs</a><a href="pricing">Pricing</a><a href="login">Sign in</a><a href="about">About</a><a href="credits">Credits &amp; citations</a><a href="terms">Terms &amp; privacy</a><a href="about-press">Press kit</a><a href="${LINKS.huggingface}" target="_blank" rel="noopener">Models on Hugging Face</a></div>
      </div>
      <div class="footer-backers">${backersStrip({ compact: true })}</div>
      <div class="footer-bottom"><span>© ${new Date().getFullYear()} SmileBERTa. <a href="terms">For research and education, not for clinical use.</a></span><span>Built with <a href="credits">RDKit · PyTorch · AutoDock Vina · 3Dmol.js</a></span></div>
    </div></footer>`;
  }

  function addBackground() {
    if (document.body.dataset.bg === 'none') return;
    document.body.insertAdjacentHTML('afterbegin', '<div class="bg-grid"></div><div class="bg-glow g1"></div><div class="bg-glow g2"></div>');
  }

  function initReveal() {
    const els = $$('.reveal:not(.in)');
    if (!('IntersectionObserver' in window)) { els.forEach((e) => e.classList.add('in')); return; }
    const io = new IntersectionObserver((entries) => entries.forEach((en) => { if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); } }), { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
    els.forEach((e) => io.observe(e));
  }

  // ── Toasts & modals ───────────────────────────────────────────────────────
  function toast(msg, type = 'info', ms = 3800) {
    let host = $('.toasts');
    if (!host) { host = h('<div class="toasts" role="status" aria-live="polite"></div>'); document.body.appendChild(host); }
    const ic = { ok: 'check', error: 'alert', info: 'info' }[type] || 'info';
    const el = h(`<div class="toast ${type}">${icon(ic, 'ti')}<div>${esc(msg)}</div></div>`);
    host.appendChild(el);
    setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 320); }, ms);
  }

  function modal({ title, body = '', actions = [{ label: 'OK', value: true, primary: true }], wide = false, onOpen }) {
    return new Promise((resolve) => {
      const back = h(`<div class="modal-back"><div class="modal ${wide ? 'wide' : ''}" role="dialog" aria-modal="true">
        <div class="modal-head row-between"><h3>${esc(title)}</h3><button class="btn btn-ghost btn-icon" data-close aria-label="Close">${icon('x')}</button></div>
        <div class="modal-body"></div><div class="modal-foot"></div></div></div>`);
      const bodyEl = back.querySelector('.modal-body');
      if (typeof body === 'string') bodyEl.innerHTML = body; else bodyEl.appendChild(body);
      const foot = back.querySelector('.modal-foot');
      const close = (v) => { back.remove(); document.removeEventListener('keydown', onKey); resolve(v); };
      actions.forEach((a) => {
        const b = h(`<button class="btn ${a.primary ? 'btn-primary' : a.danger ? 'btn-danger' : ''}">${esc(a.label)}</button>`);
        b.addEventListener('click', () => close(typeof a.value === 'function' ? a.value(back) : a.value));
        foot.appendChild(b);
      });
      if (!actions.length) foot.remove();
      back.addEventListener('click', (e) => { if (e.target === back) close(null); });
      back.querySelector('[data-close]').addEventListener('click', () => close(null));
      const onKey = (e) => { if (e.key === 'Escape') close(null); };
      document.addEventListener('keydown', onKey);
      document.body.appendChild(back);
      onOpen && onOpen(back);
      const first = back.querySelector('input, textarea, select');
      first && setTimeout(() => first.focus(), 50);
    });
  }

  async function promptText(title, label, value = '') {
    return modal({
      title, body: `<label class="field"><span>${esc(label)}</span><input class="input" id="prompt-input" value="${esc(value)}" maxlength="120"></label>`,
      actions: [{ label: 'Cancel', value: null }, { label: 'Save', primary: true, value: (m) => m.querySelector('#prompt-input').value.trim() || null }],
      onOpen: (m) => m.querySelector('#prompt-input').addEventListener('keydown', (e) => { if (e.key === 'Enter') m.querySelector('.btn-primary').click(); }),
    });
  }

  async function requireLoginModal(what = 'save your work') {
    const go = await modal({
      title: 'Sign in to continue',
      body: `<p class="text-2">Create a free account to ${esc(what)}. Everything you save is stored in your personal workspace and available on any device.</p>`,
      actions: [{ label: 'Not now', value: false }, { label: 'Sign in / Register', primary: true, value: true }],
    });
    if (go) location.href = auth.loginUrl();
    return false;
  }

  /** Save an item to the signed-in user's workspace. */
  async function saveItem(kind, defaultName, data, summary) {
    if (!auth.loggedIn()) return requireLoginModal('save ' + kind + 's to your workspace');
    const name = await promptText('Save to workspace', 'Name', defaultName);
    if (!name) return null;
    try {
      const r = await api('/items', { body: { kind, name, data, summary } });
      toast(`Saved “${name}” to your workspace`, 'ok');
      return r.id;
    } catch (e) { toast(e.message, 'error'); return null; }
  }
  async function loadItem(id) { return api('/items/' + encodeURIComponent(id)); }

  // ── Files ─────────────────────────────────────────────────────────────────
  function download(text, filename, mime = 'text/plain') {
    const blob = text instanceof Blob ? text : new Blob([text], { type: mime });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); toast('Copied to clipboard', 'ok', 1800); } catch (e) { toast('Copy failed', 'error'); }
  }
  function readFile(file) { return new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsText(file); }); }
  function parseCSV(text) {
    const lines = text.trim().split(/\r?\n/);
    if (!lines.length) return [];
    const header = lines[0].split(',').map((x) => x.trim().toLowerCase().replace(/"/g, ''));
    const idx = header.findIndex((x) => ['smiles', 'smile', 'canonical_smiles', 'structure'].includes(x));
    const out = [];
    for (let i = idx >= 0 ? 1 : 0; i < lines.length; i++) {
      if (!lines[i].trim()) continue;
      const cols = lines[i].split(',').map((c) => c.trim().replace(/^"|"$/g, ''));
      const s = idx >= 0 ? cols[idx] : cols[0];
      if (s && s.length > 1) out.push(s);
    }
    return out;
  }
  function toCSV(rows) { return rows.map((r) => r.map((c) => '"' + String(c ?? '').replace(/"/g, '""') + '"').join(',')).join('\n'); }
  function bindDropzone(el, onFile, accept) {
    const input = h(`<input type="file" hidden ${accept ? `accept="${accept}"` : ''}>`);
    el.appendChild(input);
    el.addEventListener('click', (e) => { if (e.target !== input) input.click(); });
    input.addEventListener('change', () => input.files[0] && onFile(input.files[0]));
    el.addEventListener('dragover', (e) => { e.preventDefault(); el.classList.add('drag'); });
    el.addEventListener('dragleave', () => el.classList.remove('drag'));
    el.addEventListener('drop', (e) => { e.preventDefault(); el.classList.remove('drag'); e.dataTransfer.files[0] && onFile(e.dataTransfer.files[0]); });
  }

  // ── Fragment library ──────────────────────────────────────────────────────
  const library = {
    async list() {
      if (auth.loggedIn()) { try { return (await api('/get_fragments')).fragments || []; } catch (e) { return []; } }
      return store.json('fragmentLibrary', []);
    },
    async add(smiles, props) {
      if (auth.loggedIn()) { await api('/save_fragment', { body: { smiles, props } }); return; }
      const lib = store.json('fragmentLibrary', []);
      if (lib.find((f) => f.smiles === smiles)) throw new Error('Fragment already in library');
      lib.unshift({ smiles, props: JSON.stringify(props || {}) });
      store.setJson('fragmentLibrary', lib);
    },
    async remove(smiles) {
      if (auth.loggedIn()) { await api('/delete_fragment', { method: 'DELETE', body: { smiles } }); return; }
      store.setJson('fragmentLibrary', store.json('fragmentLibrary', []).filter((f) => f.smiles !== smiles));
    },
  };

  // ── Hand-off between tools (e.g. "Dock this molecule") ────────────────────
  // ── Model feedback ────────────────────────────────────────────────────────
  // Signal for improving SmileBERTa's own models. Nothing is sent unless the
  // person rates a prediction AND has opted in — the molecule they were working
  // on is the sensitive part, and some of it will be unpublished.

  const CONSENT_KEY = 'sb_train_consent';

  const CONSENT_COPY = `
    <p class="text-2" style="font-size:.89rem;line-height:1.65;margin:0 0 12px">
      SmileBERTa's fragment model is trained by one person on limited data. Your corrections are
      the most useful thing that exists for making it better.
    </p>
    <p class="text-2" style="font-size:.89rem;line-height:1.65;margin:0 0 12px">
      If you turn this on, then <b>each time you rate a prediction</b> we store that rating along
      with the molecule you entered, the fragment the model produced, any correction you give, and
      the target you chose. It may be used to retrain the model and to report accuracy.
    </p>
    <ul class="text-2" style="font-size:.86rem;line-height:1.6;margin:0 0 12px;padding-left:20px">
      <li>Only ratings are stored. Predictions you don't rate are never recorded.</li>
      <li><b>Don't turn this on for unpublished or confidential structures.</b></li>
      <li>You can turn it off at any time in your Workspace.</li>
    </ul>`;

  async function askConsent() {
    const ok = await modal({
      title: 'Help improve the model?',
      body: CONSENT_COPY,
      actions: [{ label: 'Not now', value: false }, { label: 'Yes, use my ratings', value: true, primary: true }],
    });
    if (!ok) return false;
    store.set(CONSENT_KEY, '1');
    if (auth.loggedIn()) {
      try { await api('/account/consent', { body: { train_consent: true } }); } catch (e) { /* local flag still applies */ }
    }
    return true;
  }

  function hasConsent() { return store.get(CONSENT_KEY) === '1'; }

  async function sendFeedback(payload) {
    if (!hasConsent() && !(await askConsent())) return false;
    try {
      await api('/feedback', { body: { ...payload, consent: true } });
      toast('Thanks. That helps make the model better', 'ok');
      return true;
    } catch (e) {
      toast(e.message || 'Could not send feedback', 'error');
      return false;
    }
  }

  /** Render a rate-this-prediction bar into `el`. */
  function feedbackWidget(el, { tool, input_smiles, output_smiles, target, label = 'prediction' }) {
    if (!el) return;
    el.innerHTML = `
      <div class="fb-bar">
        <span class="fb-q">Was this ${esc(label)} useful?</span>
        <div class="row" style="gap:6px;flex-wrap:wrap">
          <button class="btn btn-xs" data-fb="up">${icon('check')} Good</button>
          <button class="btn btn-xs" data-fb="down">${icon('x')} Wrong</button>
          <button class="btn btn-xs" data-fb="edit">${icon('pen')} Fix it</button>
        </div>
      </div>`;
    const done = (msg) => { el.innerHTML = `<div class="fb-bar"><span class="fb-q">${esc(msg)}</span></div>`; };

    $$('[data-fb]', el).forEach((b) => b.addEventListener('click', async () => {
      const verdict = b.dataset.fb;
      const base = { tool, input_smiles, output_smiles, target };
      if (verdict !== 'edit') {
        if (await sendFeedback({ ...base, verdict })) done('Thanks. Feedback recorded.');
        return;
      }
      const corrected = await modal({
        title: 'What should it have been?',
        body: `<p class="text-2" style="font-size:.86rem;margin:0 0 12px">A correction is worth far more
          than a thumbs-down. It tells the model what the right answer looks like.</p>
          <label class="field"><span>Correct fragment (SMILES)</span>
          <input class="input mono" id="fb-smi" value="${esc(output_smiles || '')}" spellcheck="false"></label>
          <label class="field" style="margin-bottom:0"><span>Anything worth knowing? (optional)</span>
          <input class="input" id="fb-note" maxlength="300" placeholder="e.g. missed the hinge binder"></label>`,
        actions: [{ label: 'Cancel', value: null },
                  { label: 'Submit correction', primary: true,
                    value: (m) => ({ smi: m.querySelector('#fb-smi').value.trim(),
                                     note: m.querySelector('#fb-note').value.trim() }) }],
      });
      if (!corrected || !corrected.smi) return;
      if (corrected.smi === output_smiles) {
        toast('That is the same structure the model gave', 'error');
        return;
      }
      if (!(await validSmiles(corrected.smi))) {
        toast('That does not parse as a valid SMILES', 'error');
        return;
      }
      if (await sendFeedback({ ...base, verdict: 'edit', corrected: corrected.smi, note: corrected.note })) {
        done('Thanks. Correction recorded.');
      }
    }));
  }

  function handoff(target, payload) {
    try { sessionStorage.setItem('sb_handoff_' + target, JSON.stringify(payload)); } catch (e) { /* ignore */ }
    location.href = target;
  }
  function takeHandoff(target) {
    try { const v = sessionStorage.getItem('sb_handoff_' + target); sessionStorage.removeItem('sb_handoff_' + target); return v ? JSON.parse(v) : null; } catch (e) { return null; }
  }

  // ── Chemistry: 2D depiction via RDKit.js (WASM) with server fallback ──────
  const RDKIT_URL = 'https://unpkg.com/@rdkit/rdkit@2025.3.4-1.0.0/dist/';
  let rdkitPromise = null;
  function loadRDKit() {
    if (rdkitPromise) return rdkitPromise;
    rdkitPromise = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = RDKIT_URL + 'RDKit_minimal.js';
      s.onload = () => window.initRDKitModule({ locateFile: () => RDKIT_URL + 'RDKit_minimal.wasm' })
        .then((R) => { try { R.prefer_coordgen(true); } catch (e) { /* older builds */ } resolve(R); }).catch(reject);
      s.onerror = () => reject(new Error('RDKit.js failed to load'));
      document.head.appendChild(s);
    });
    rdkitPromise.catch(() => { rdkitPromise = null; });
    return rdkitPromise;
  }
  const DARK_PALETTE = { '-1': [0.85, 0.88, 0.94], 6: [0.85, 0.88, 0.94], 7: [0.45, 0.62, 1.0], 8: [1.0, 0.42, 0.42], 9: [0.45, 0.9, 0.55], 16: [1.0, 0.85, 0.3], 17: [0.4, 0.92, 0.5], 35: [0.85, 0.45, 0.3], 15: [1.0, 0.6, 0.2], 53: [0.75, 0.4, 0.95], 1: [0.75, 0.78, 0.84] };
  async function depictSVG(smiles, { width = 360, height = 260, highlight = null } = {}) {
    try {
      const R = await loadRDKit();
      const mol = R.get_mol(smiles);
      if (!mol || !mol.is_valid()) { mol && mol.delete(); throw new Error('invalid'); }
      const details = { width, height, bondLineWidth: 1.6, backgroundColour: [0, 0, 0, 0], atomColourPalette: DARK_PALETTE, fixedFontSize: 14, padding: 0.08, clearBackground: false };
      if (highlight) { details.atoms = highlight; details.highlightColour = [0.13, 0.83, 0.93]; }
      const svg = mol.get_svg_with_highlights(JSON.stringify(details));
      mol.delete();
      return svg;
    } catch (e) {
      const res = await api('/depict', { body: { smiles, width, height, dark: true }, raw: true });
      return res.text();
    }
  }
  async function depict(el, smiles, opts = {}) {
    if (!el) return;
    el.innerHTML = '<div class="skeleton" style="width:80%;height:70%;min-height:140px"></div>';
    try { el.innerHTML = await depictSVG(smiles, opts); } catch (e) { el.innerHTML = `<div class="empty">${icon('alert')}<div>Could not draw structure</div></div>`; }
  }
  async function validSmiles(smiles) {
    if (!smiles) return false;
    try { const R = await loadRDKit(); const m = R.get_mol(smiles); const ok = !!m && m.is_valid(); m && m.delete(); return ok; } catch (e) { return true; }
  }
  async function canonical(smiles) {
    try { const R = await loadRDKit(); const m = R.get_mol(smiles); if (!m) return smiles; const s = m.get_smiles(); m.delete(); return s; } catch (e) { return smiles; }
  }

  // ── 3D viewer helpers (3Dmol.js) ──────────────────────────────────────────
  function viewer3d(el, opts = {}) {
    if (!window.$3Dmol) throw new Error('3Dmol.js not loaded');
    el.innerHTML = '';
    return window.$3Dmol.createViewer(el, Object.assign({ backgroundColor: '#070a12', antialias: true, id: el.id ? el.id + '-gl' : undefined }, opts));
  }
  async function show3DFromSmiles(el, smiles, style = 'ballstick') {
    el.innerHTML = '<div class="empty"><span class="spinner"></span><div style="margin-top:10px">Generating 3D conformer…</div></div>';
    const data = await api('/get_3d_structure', { body: { smiles } });
    const v = viewer3d(el);
    v.addModel(data.sdf || data.pdb, data.sdf ? 'sdf' : 'pdb');
    applyMolStyle(v, style);
    v.zoomTo(); v.render(); v.zoom(0.9);
    return { viewer: v, data };
  }
  function applyMolStyle(v, style) {
    const s = {
      ballstick: { stick: { radius: 0.14, colorscheme: 'Jmol' }, sphere: { scale: 0.25, colorscheme: 'Jmol' } },
      stick: { stick: { radius: 0.18, colorscheme: 'Jmol' } },
      sphere: { sphere: { colorscheme: 'Jmol' } },
      line: { line: { colorscheme: 'Jmol' } },
    }[style] || { stick: {} };
    v.setStyle({}, s);
    v.render();
  }

  // ── Molecule property helpers (shared rendering) ──────────────────────────
  function propertyTiles(p, opts = {}) {
    if (!p) return '';
    const t = (v, k, unit = '', cls = '') => `<div class="stat ${cls}"><div class="v">${v}${unit ? `<small>${unit}</small>` : ''}</div><div class="k">${k}</div></div>`;
    const ro3 = opts.ruleOfThree;
    return `<div class="stat-grid">
      ${t(fmt(p.molecular_weight, 1), 'Molecular weight', 'Da', ro3 ? (p.molecular_weight <= 300 ? 'pass' : 'fail') : '')}
      ${t(fmt(p.log_p, 2), 'cLogP', '', ro3 ? (p.log_p <= 3 ? 'pass' : 'fail') : '')}
      ${t(p.hydrogen_bond_donors, 'H-bond donors', '', ro3 ? (p.hydrogen_bond_donors <= 3 ? 'pass' : 'fail') : '')}
      ${t(p.hydrogen_bond_acceptors, 'H-bond acceptors', '', ro3 ? (p.hydrogen_bond_acceptors <= 3 ? 'pass' : 'fail') : '')}
      ${t(fmt(p.tpsa, 1), 'TPSA', 'Å²')}
      ${p.rotatable_bonds !== undefined ? t(p.rotatable_bonds, 'Rotatable bonds', '', ro3 ? (p.rotatable_bonds <= 3 ? 'pass' : 'fail') : '') : ''}
      ${p.qed !== undefined && p.qed !== null ? t(fmt(p.qed, 2), 'QED score') : ''}
      ${p.heavy_atoms !== undefined ? t(p.heavy_atoms, 'Heavy atoms') : ''}
    </div>`;
  }
  function druglikeBadges(p) {
    if (!p) return '';
    const b = [];
    if (p.lipinski_pass !== undefined) b.push(`<span class="badge ${p.lipinski_pass ? 'green' : 'red'}">${icon(p.lipinski_pass ? 'check' : 'x')} Lipinski ${p.lipinski_violations} violation${p.lipinski_violations === 1 ? '' : 's'}</span>`);
    if (p.veber_pass !== undefined) b.push(`<span class="badge ${p.veber_pass ? 'green' : 'amber'}">${icon(p.veber_pass ? 'check' : 'alert')} Veber</span>`);
    if (p.qed !== undefined && p.qed !== null) b.push(`<span class="badge ${p.qed >= 0.5 ? 'cyan' : 'amber'}">QED ${fmt(p.qed, 2)}</span>`);
    if (p.formula) b.push(`<span class="badge">${esc(p.formula)}</span>`);
    return `<div class="row" style="gap:6px">${b.join('')}</div>`;
  }

  // ── Boot ──────────────────────────────────────────────────────────────────
  // Bert rides along on every page. The scripts are pulled in here rather than
  // added to each page's <head>, so a page only has to load core.js to get him.
  // Paths resolve against core.js's own URL, which survives clean addresses
  // ("/builder") and any future move of the assets folder. async=false keeps the
  // engine ahead of the launcher that uses it.
  const BERT_SCRIPTS = ['bert-chat.js', 'bert-launcher.js'];

  function loadBert() {
    if (document.getElementById('bert-chat-js')) return;
    let base = 'assets/js/';
    try {
      const self = document.querySelector('script[src*="core.js"]');
      if (self) base = new URL(self.getAttribute('src'), location.href).href.replace(/core\.js.*$/, '');
    } catch (e) { /* fall back to the relative path */ }
    BERT_SCRIPTS.forEach((name, i) => {
      const s = document.createElement('script');
      s.src = base + name;
      s.async = false;
      if (i === 0) s.id = 'bert-chat-js';
      document.head.appendChild(s);
    });
  }

  function boot() {
    // Clean addresses: "/builder" instead of "/builder.html", "/" instead of "/index.html"
    // (keeps any ?query and #section). The static host serves both forms.
    if (/\.html$/.test(location.pathname) && history.replaceState) {
      const clean = location.pathname.replace(/index\.html$/, '').replace(/\.html$/, '');
      history.replaceState(null, '', clean + location.search + location.hash);
    }
    addBackground();
    renderNav();
    renderFooter();
    renderBackers();
    initReveal();
    pingHealth();
    loadBert();
    // Keep the admin flag in sync with the server (it is controlled by ADMIN_USERNAMES on the API).
    if (auth.loggedIn()) api('/me').then((me) => { if (!!me.is_admin !== auth.isAdmin()) { store.set('auth_admin', me.is_admin ? '1' : '0'); renderNav(); } }).catch(() => {});
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();

  window.SB = {
    API, DOCK_API, api, auth, store, icon, LOGO, TOOLS, LEARN,
    TOOL_COUNT, TOOL_COUNT_WORD, AGENT_SKILLS, TOOL_CATEGORIES,
    BACKERS, BACKERS_LINE, PROGRAM, LINKS, TIERS, PACKS, backersStrip, limitReached, reportError, usageSummary, usageMeterHtml,
    esc, $, $$, h, sleep, fmt, debounce, param,
    toast, modal, promptText, requireLoginModal, saveItem, loadItem, download, copy, readFile, parseCSV, toCSV, bindDropzone,
    library, handoff, takeHandoff, loadRDKit, depictSVG, depict, validSmiles, canonical, viewer3d, show3DFromSmiles, applyMolStyle,
    feedbackWidget, sendFeedback, hasConsent, askConsent, clientId,
    propertyTiles, druglikeBadges, onStatus, initReveal, status,
  };
})();
