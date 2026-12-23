/* Docking page — AutoDock Vina via the SmileBERTa API. */
(function () {
  const { $, $$, api, esc, icon, fmt, toast, depict, saveItem, download } = SB;

  const RECEPTORS = [
    ['1HSG', 'HIV-1 protease'], ['6LU7', 'SARS-CoV-2 Mpro'], ['1M17', 'EGFR kinase'], ['4EY7', 'Acetylcholinesterase'], ['3PTB', 'Trypsin'],
  ];
  const LIGANDS = [
    ['Indinavir', 'CC(C)(C)NC(=O)[C@@H]1CN(Cc2cccnc2)CCN1C[C@@H](O)C[C@@H](Cc1ccccc1)C(=O)N[C@@H]1c2ccccc2C[C@@H]1O'],
    ['Erlotinib', 'COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC'],
    ['Donepezil', 'COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2'],
    ['Benzamidine', 'NC(=N)c1ccccc1'],
    ['Ibuprofen', 'CC(C)Cc1ccc(C(C)C(=O)O)cc1'],
  ];
  // Solvent, buffer, cryoprotectant, sugar and ion residues — never the ligand a
  // structure was solved to show. Mirrors EXCLUDE_RESIDUES in redock.py, so the
  // "Validate this setup" button only appears when the server would accept the
  // structure. Keep the two lists in step.
  const SKIP_HET = new Set(['HOH', 'DOD', 'WAT', 'SO4', 'PO4', 'GOL', 'EDO', 'PEG', 'PG4', '1PE', 'P6G', 'MES',
    'TRS', 'ACT', 'ACY', 'DMS', 'IMD', 'FMT', 'CIT', 'TLA', 'MPD', 'BME', 'NAG', 'MAN',
    'BMA', 'FUC', 'GAL', 'NDG', 'HEZ', 'NO3', 'SCN', 'EPE', 'CL', 'BR', 'IOD', 'NA',
    'K', 'MG', 'CA', 'ZN', 'MN', 'FE', 'FE2', 'CU', 'NI', 'CD', 'HG', 'CO', 'SR', 'CS']);
  // Validation rules, also mirrored from redock.py.
  const MIN_LIG_HEAVY = 8;      // smaller HETATM residues are additives, not ligands
  const COVALENT_CUTOFF = 2.1;  // Å: a ligand atom this close to the protein is bonded to it

  let viewer = null, receptor = null, recModel = null, poseModel = null;
  let ligMolblock = null, job = null, result = null, currentPose = 0, picking = false;
  let valCrystal = null, valDocked = null, validating = false;

  // ── PDB parsing ──────────────────────────────────────────────────────────
  function element(line) {
    return (line.slice(76, 78).trim() || line.slice(12, 16).replace(/[^A-Za-z]/g, '').slice(0, 1)).toUpperCase();
  }

  function parsePDB(text) {
    const chains = new Map(), hets = new Map(); let title = '', n = 0;
    const atoms = [], protHeavy = [];
    for (const line of text.split(/\r?\n/)) {
      if (line.startsWith('TITLE')) title += line.slice(10).trim() + ' ';
      if (line.startsWith('ENDMDL')) break;
      const rec = line.slice(0, 6);
      if (rec !== 'ATOM  ' && rec !== 'HETATM') continue;
      const resn = line.slice(17, 20).trim().toUpperCase(), ch = line.slice(21, 22), resi = line.slice(22, 27).trim();
      const alt = line.slice(16, 17), el = element(line);
      const p = [parseFloat(line.slice(30, 38)), parseFloat(line.slice(38, 46)), parseFloat(line.slice(46, 54))];
      n++;
      if (rec === 'ATOM  ') {
        const c = chains.get(ch) || { id: ch, residues: new Set(), atoms: 0 }; c.residues.add(resi); c.atoms++; chains.set(ch, c); atoms.push(p);
        if (el !== 'H' && el !== 'D' && (alt === ' ' || alt === 'A')) protHeavy.push(p);
      } else if (!SKIP_HET.has(resn)) {
        const k = `${resn} ${ch}${resi}`;
        const h = hets.get(k) || { key: k, resn, chain: ch, resi, pts: [], heavy: [] };
        h.pts.push(p);
        if (el !== 'H' && el !== 'D' && (alt === ' ' || alt === 'A')) h.heavy.push(p);
        hets.set(k, h);
      }
    }
    hets.forEach((h) => {
      const c = [0, 1, 2].map((k) => h.pts.reduce((s, p) => s + p[k], 0) / h.pts.length);
      const ext = [0, 1, 2].map((k) => Math.max(...h.pts.map((p) => p[k])) - Math.min(...h.pts.map((p) => p[k])));
      h.center = c; h.size = ext.map((e) => Math.min(40, Math.max(18, Math.ceil(e + 10))));
    });
    const center = atoms.length ? [0, 1, 2].map((k) => atoms.reduce((s, p) => s + p[k], 0) / atoms.length) : [0, 0, 0];
    const ligands = [...hets.values()].filter((h) => h.pts.length >= 6);
    return { title: title.trim(), atoms: n, chains: [...chains.values()].map((c) => ({ id: c.id, residues: c.residues.size, atoms: c.atoms })), ligands, center, entities: ligandEntities([...hets.values()], protHeavy) };
  }

  // Ligands are not always one residue: 6LU7's inhibitor is deposited as three
  // linked components. Residues whose heavy atoms are within bonding distance of
  // each other are one ligand entity. Mirrors _bonded_groups() in redock.py.
  function ligandEntities(hets, protHeavy) {
    const parent = hets.map((_, i) => i);
    const find = (i) => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; } return i; };
    for (let i = 0; i < hets.length; i++) {
      for (let j = i + 1; j < hets.length; j++) {
        if (find(i) === find(j)) continue;
        if (minDistance(hets[i].heavy, hets[j].heavy) < COVALENT_CUTOFF) parent[find(j)] = find(i);
      }
    }
    const groups = new Map();
    hets.forEach((h, i) => { const k = find(i); (groups.get(k) || groups.set(k, []).get(k)).push(h); });
    return [...groups.values()].map((group) => {
      group.sort((a, b) => b.heavy.length - a.heavy.length || a.key.localeCompare(b.key));
      const heavy = group.flatMap((h) => h.heavy);
      return { resn: group[0].resn, chain: group[0].chain, resi: group[0].resi, heavy,
        residues: group.map((h) => h.key), covalent: minDistance(heavy, protHeavy) < COVALENT_CUTOFF };
    });
  }

  function minDistance(a, b) {
    if (!a.length || !b.length) return Infinity;
    let best = Infinity;
    for (const p of a) {
      for (const q of b) {
        const dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
        const d = dx * dx + dy * dy + dz * dz;
        if (d < best) best = d;
      }
    }
    return Math.sqrt(best);
  }

  // The ligand the server would pick: entities (bonded groups of HETATM
  // residues) of at least 8 heavy atoms, not covalently bound to the protein and
  // made of a single chemical component, most heavy atoms first with chain and
  // residue number breaking ties. Mirrors choose_ligand() in redock.py — when
  // one changes, change the other.
  function validationLigand(info) {
    const ok = info.entities.filter((e) => e.heavy.length >= MIN_LIG_HEAVY)
      .sort((a, b) => b.heavy.length - a.heavy.length || a.chain.localeCompare(b.chain) || a.resi.localeCompare(b.resi));
    if (!ok.length) return { ligand: null, reason: 'none' };
    const free = ok.filter((e) => !e.covalent);
    if (!free.length) return { ligand: null, reason: 'covalent', comp: ok[0].resn };
    const single = free.filter((e) => e.residues.length === 1);
    if (!single.length) return { ligand: null, reason: 'multi', comp: free[0].residues.join(' + ') };
    return { ligand: single[0], reason: null };
  }

  // ── Viewer ───────────────────────────────────────────────────────────────
  function selectedChains() { return $$('[data-chain]:checked').map((c) => c.dataset.chain); }
  function styleReceptor() {
    if (!recModel) return;
    const st = $('#rec-style .active').dataset.s;
    viewer.removeAllSurfaces();
    recModel.setStyle({}, {});
    const chains = selectedChains();
    const sel = { chain: chains, hetflag: false };
    // Fade the ribbon once a pose is shown so it never hides the ligand.
    if (st === 'cartoon') recModel.setStyle(sel, { cartoon: { colorscheme: 'chain', opacity: (poseModel || valDocked) ? 0.45 : 0.92, thickness: 0.4 } });
    if (st === 'lines') recModel.setStyle(sel, { line: { colorscheme: 'Jmol' } });
    if (st === 'surface') { recModel.setStyle(sel, { cartoon: { color: '#334155', opacity: 0.4 } }); viewer.addSurface($3Dmol.SurfaceType.MS, { opacity: 0.75, colorscheme: { prop: 'b', gradient: 'rwb' } }, { model: recModel, chain: chains, hetflag: false }); }
    if ($('#show-het').checked && !valCrystal) recModel.setStyle({ hetflag: true, not: { resn: [...SKIP_HET] } }, { stick: { radius: 0.18, colorscheme: 'grayCarbon' } });
    if (poseModel && $('#show-site').checked && result) {
      const res = (result.poses[currentPose].interactions.residues || []).map((r) => r.residue.split(' ')[1]);
      res.forEach((cr) => recModel.setStyle({ chain: cr[0], resi: cr.slice(1), hetflag: false }, { stick: { radius: 0.14, colorscheme: 'whiteCarbon' }, cartoon: st === 'cartoon' ? { colorscheme: 'chain', opacity: 0.45 } : undefined }));
    }
    drawOverlays();
  }
  function getBox() { return { c: ['cx', 'cy', 'cz'].map((k) => +$('#' + k).value), s: ['sx', 'sy', 'sz'].map((k) => +$('#' + k).value) }; }
  function setBox(c, s) { ['cx', 'cy', 'cz'].forEach((k, i) => ($('#' + k).value = (+c[i]).toFixed(2))); if (s) ['sx', 'sy', 'sz'].forEach((k, i) => ($('#' + k).value = Math.round(s[i]))); drawOverlays(); markSteps(); }
  function drawOverlays() {
    if (!viewer) return;
    viewer.removeAllShapes(); viewer.removeAllLabels();
    if (receptor && $('#show-box').checked) {
      const { c, s } = getBox();
      // Wireframe only. A filled box — even at opacity 0.05 — still writes to the
      // depth buffer, so any protein enclosed by the box was culled and vanished.
      viewer.addBox({ center: { x: c[0], y: c[1], z: c[2] }, dimensions: { w: s[0], h: s[1], d: s[2] }, wireframe: true, color: '#22d3ee' });
    }
    if (result && poseModel) {
      const p = result.poses[currentPose];
      (p.interactions.hbonds || []).forEach((hb) => {
        const a = { x: hb.p[0], y: hb.p[1], z: hb.p[2] }, b = { x: hb.l[0], y: hb.l[1], z: hb.l[2] };
        viewer.addCylinder({ start: a, end: b, radius: 0.06, color: '#fbbf24', dashed: true, fromCap: 1, toCap: 1 });
        viewer.addLabel(hb.distance.toFixed(2) + ' Å', { position: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 }, fontSize: 10, fontColor: '#fde68a', backgroundColor: '#1a1405', backgroundOpacity: 0.8, inFront: true });
      });
      if ($('#show-site').checked) (p.interactions.residues || []).slice(0, 14).forEach((r) => {
        const [resn, cr] = r.residue.split(' ');
        const at = recModel.selectedAtoms({ chain: cr[0], resi: cr.slice(1), atom: 'CA' })[0];
        if (at) viewer.addLabel(resn + cr.slice(1), { position: at, fontSize: 10, fontColor: '#e2e8f0', backgroundColor: '#0b1020', backgroundOpacity: 0.7, inFront: true });
      });
    }
    viewer.render();
  }

  async function loadReceptor(text, label, pdbId = null) {
    receptor = { text, label, pdbId, info: parsePDB(text) };
    if (!receptor.info.chains.length) { receptor = null; return toast('No protein chains found in this file', 'error'); }
    // Every model reference becomes stale here, so drop them before anything
    // tries to remove one individually.
    viewer.removeAllModels(); poseModel = null; result = null; valCrystal = null; valDocked = null;
    recModel = viewer.addModel(text, 'pdb');
    $('#stage-empty').classList.add('hidden');
    const info = receptor.info;
    $('#rec-info').innerHTML = `<div class="hud-card" style="padding:12px"><div class="row-between"><b>${esc(label)}</b><span class="badge">${info.atoms.toLocaleString()} atoms</span></div>
      ${info.title ? `<div class="muted" style="font-size:.76rem;margin:6px 0 10px;line-height:1.4">${esc(info.title.slice(0, 140))}</div>` : ''}
      <div class="label" style="margin-top:8px">Chains to keep</div><div class="row" style="gap:10px">${info.chains.map((c) => `<label class="check"><input type="checkbox" data-chain="${esc(c.id)}" checked> ${esc(c.id || '_')} <span class="muted" style="font-size:.72rem">(${c.residues})</span></label>`).join('')}</div>
      <div class="label" style="margin-top:10px">Co-crystallised ligands</div>${info.ligands.length ? info.ligands.map((h, i) => `<div class="lig-row"><span class="mono grow">${esc(h.key)}</span><button class="btn btn-xs" data-lig="${i}">Box here</button></div>`).join('') : '<div class="muted" style="font-size:.78rem">None found. Use the protein center or pick a point.</div>'}</div>`;
    $$('[data-chain]').forEach((c) => c.addEventListener('change', styleReceptor));
    $$('[data-lig]').forEach((b) => b.addEventListener('click', () => { const h = info.ligands[+b.dataset.lig]; setBox(h.center, h.size); viewer.zoomTo({ within: { distance: 8, sel: { resn: h.resn, chain: h.chain } } }, 600); }));
    if (info.ligands.length) setBox(info.ligands[0].center, info.ligands[0].size); else setBox(info.center, [26, 26, 26]);
    styleReceptor();
    viewer.zoomTo(); viewer.render();
    $('#hud').classList.remove('hidden'); $('#hud').textContent = `${label} · ${info.chains.length} chain(s) · ${info.ligands.length} ligand(s)`;
    resetResults();
    offerValidation();
    markSteps();
  }

  async function fetchPDB(id) {
    id = (id || '').trim().toUpperCase();
    if (!/^[0-9][A-Z0-9]{3}$/.test(id)) return toast('PDB IDs are 4 characters, e.g. 1HSG', 'error');
    const btn = $('#fetch'); btn.classList.add('loading');
    try {
      const r = await fetch(`https://files.rcsb.org/download/${id}.pdb`);
      if (!r.ok) throw new Error(`Structure ${id} not found (or only available as mmCIF)`);
      await loadReceptor(await r.text(), id, id);
      toast(`Loaded ${id} from RCSB`, 'ok');
    } catch (e) { toast(e.message, 'error'); } finally { btn.classList.remove('loading'); }
  }

  // ── Ligand ───────────────────────────────────────────────────────────────
  const previewLig = SB.debounce(async () => {
    const s = $('#lig-smiles').value.trim();
    if (!s) { $('#lig-preview').innerHTML = '<span class="muted" style="font-size:.8rem">Ligand preview</span>'; markSteps(); return; }
    if (await SB.validSmiles(s)) depict($('#lig-preview'), s, { width: 280, height: 150 }); else $('#lig-preview').innerHTML = '<span style="color:var(--red);font-size:.8rem">Invalid SMILES</span>';
    markSteps();
  }, 350);

  function markSteps() {
    $('#st-1').classList.toggle('done', !!receptor);
    $('#st-2').classList.toggle('done', !!($('#lig-smiles').value.trim() || ligMolblock));
    $('#st-3').classList.toggle('done', !!receptor);
  }

  // ── Redocking validation ─────────────────────────────────────────────────
  // "How much should I trust docking in this pocket?" answered the only honest
  // way available: dock the structure's own ligand back and measure the error
  // against the experimental pose.

  function clearValidation() {
    if (valCrystal) { viewer.removeModel(valCrystal); valCrystal = null; }
    if (valDocked) { viewer.removeModel(valDocked); valDocked = null; }
    $('#validate-result').classList.add('hidden');
  }

  function offerValidation() {
    const ctrls = $('#validate-controls'), none = $('#validate-none');
    ctrls.classList.add('hidden'); none.classList.add('hidden'); none.innerHTML = '';
    clearValidation();
    if (!receptor) return;
    const { ligand, reason, comp } = validationLigand(receptor.info);
    if (!receptor.pdbId) {
      // Validation re-fetches the structure by ID server-side, so the run is
      // reproducible and cacheable. An uploaded file has no ID to fetch.
      if (ligand) none.innerHTML = `<p class="kbd-hint" style="margin:0">Fetch this structure by PDB ID to validate the setup against its co-crystallised ligand.</p>`;
      none.classList.toggle('hidden', !ligand);
      return;
    }
    if (ligand) {
      ctrls.classList.remove('hidden');
      const btn = $('#validate');
      btn.innerHTML = icon('check') + ' Validate this setup';
      btn.title = `Redocks ${ligand.resn} (chain ${ligand.chain}, ${ligand.heavy.length} heavy atoms)`;
      return;
    }
    none.classList.remove('hidden');
    none.innerHTML = `<p class="kbd-hint" style="margin:0">${reason === 'covalent'
      ? `The ligand in this structure (${esc(comp)}) is covalently bound to the protein. Redocking a covalent ligand with a non-covalent protocol would not mean anything, so validation is not available here.`
      : reason === 'multi'
        ? `The ligand in this structure is deposited as several linked components (${esc(comp)}). Rebuilding it from its chemical definition is not something this check can do reliably, so validation is not available here.`
        : 'This structure has no co-crystallised ligand, so the setup cannot be validated automatically.'}</p>`;
  }

  async function validate() {
    if (!receptor || !receptor.pdbId || validating) return;
    const btn = $('#validate');
    validating = true; btn.classList.add('loading');
    clearValidation();
    $('#run-progress').classList.remove('hidden'); $('#run-progress > div').style.width = '2%';
    $('#run-log').classList.remove('hidden'); $('#run-log').textContent = '';
    $('#run-status').innerHTML = 'Submitting validation run…';
    try {
      const body = { pdb_id: receptor.pdbId, exhaustiveness: +$('#exh').value, num_poses: +$('#modes').value };
      const sub = await api('/dock/validate', { body, timeout: 120000, base: SB.DOCK_API, auth: false });
      const t0 = Date.now();
      while (true) {
        const v = await api('/dock/validate/' + sub.job_id, { timeout: 60000, base: SB.DOCK_API, auth: false });
        if (v.status === 'done') { showValidation(v); break; }
        if (v.status === 'error') throw new Error(v.error || 'Validation failed');
        $('#run-progress > div').style.width = (v.progress || 0) + '%';
        $('#run-status').innerHTML = `<b style="color:#fff">Validating ${esc(v.pdb_id || receptor.pdbId)}: ${esc(v.message || 'working')}</b> <span class="muted">· ${Math.round((Date.now() - t0) / 1000)}s</span>`;
        if (v.log) { $('#run-log').innerHTML = v.log.map((l) => `<div class="${l.includes('Error') ? 'err' : l.includes('Done') ? 'ok' : ''}">${esc(l)}</div>`).join(''); $('#run-log').scrollTop = 1e6; }
        await SB.sleep(2000);
      }
    } catch (e) {
      $('#validate-result').classList.remove('hidden');
      $('#validate-result').innerHTML = `<div class="notice">${esc(e.message)}</div>`;
      $('#run-status').innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`;
    } finally {
      validating = false; btn.classList.remove('loading');
      btn.innerHTML = icon('check') + ' Validate this setup';
      $('#run-progress').classList.add('hidden');
    }
  }

  function showValidation(v) {
    const band = { reliable: 'Reliable', marginal: 'Marginal', unreliable: 'Unreliable' }[v.verdict] || '–';
    const lig = v.ligand || {};
    const s = v.settings || {};
    const best = v.best_pose || {};
    $('#validate-result').classList.remove('hidden');
    $('#validate-result').innerHTML = `
      <div class="verdict ${esc(v.verdict)}">
        <div class="vt"><span class="vr">${fmt(v.top_pose.rmsd, 1)} Å</span><span>${band}</span></div>
        <p>${esc(v.message)}</p>
      </div>
      <div style="margin-top:10px">
        <div class="vrow" style="border-top:0"><span>Top-pose RMSD vs crystal</span><b>${fmt(v.top_pose.rmsd, 1)} Å</b></div>
        <div class="vrow"><span>Top-pose Vina score</span><b>${fmt(v.top_pose.score, 1)} kcal/mol</b></div>
        <div class="vrow"><span>Best of ${v.poses ? v.poses.length : s.num_poses} poses</span><b>${fmt(best.rmsd, 1)} Å <span class="muted" style="font-weight:400">(rank ${best.rank})</span></b></div>
        <div class="vrow"><span>Ligand</span><b>${esc(lig.comp_id || '?')}</b></div>
        <div class="vrow"><span></span><span style="text-align:right">${esc(lig.name || '')}</span></div>
        <div class="vrow"><span>Settings</span><b>exh ${esc(s.exhaustiveness)} · ${esc(s.num_poses)} poses</b></div>
        <div class="vrow"><span>Validation box</span><b>${(v.box.size || []).map((x) => Math.round(x)).join('×')} Å</b></div>
        ${v.cached ? `<div class="vrow"><span>Cached result</span><b>${esc((v.computed_at || '').slice(0, 10))}</b></div>` : ''}
      </div>
      ${v.crystal_sdf && v.docked_sdf ? `<div style="margin-top:10px">
        <div class="label">Overlay in the viewer</div>
        <label class="check"><input type="checkbox" id="val-show-crystal" checked> <span class="swatch" style="background:#fbbf24"></span> Crystal pose (${esc(lig.comp_id || '')})</label>
        <label class="check"><input type="checkbox" id="val-show-docked" checked> <span class="swatch" style="background:#22d3ee"></span> Docked top pose</label>
      </div>` : ''}
      ${v.note ? `<p class="kbd-hint" style="margin:9px 0 0">${esc(v.note)}</p>` : ''}
      <p class="kbd-hint" style="margin:9px 0 0">Measured as symmetry-corrected heavy-atom RMSD without superposition. The ligand was rebuilt from its chemical definition and re-embedded (${fmt(v.start_rmsd, 1)} Å from the crystal pose before docking), so this is a real test.
        <a href="learn-docking#redocking">What does this mean?</a></p>`;
    if (v.crystal_sdf && v.docked_sdf) {
      // One viewer, two extra models. A real docking pose and a validation
      // overlay would fight over the same space, so showing one clears the other.
      if (poseModel) { viewer.removeModel(poseModel); poseModel = null; }
      valCrystal = viewer.addModel(v.crystal_sdf, 'sdf');
      valDocked = viewer.addModel(v.docked_sdf, 'sdf');
      styleReceptor();      // fades the ribbon so the two poses stay visible
      styleValidation();
      $('#val-show-crystal').addEventListener('change', styleValidation);
      $('#val-show-docked').addEventListener('change', styleValidation);
      viewer.zoomTo({ within: { distance: 11, sel: { model: valCrystal } } }, 700);
    }
    $('#run-status').innerHTML = `<b style="color:#fff">Validation complete</b> <span class="muted">· top-pose RMSD ${fmt(v.top_pose.rmsd, 1)} Å (${band.toLowerCase()})${v.cached ? ', from cache' : ''}</span>`;
    toast(`${receptor.pdbId}: ${band.toLowerCase()}, ${fmt(v.top_pose.rmsd, 1)} Å RMSD`,
      v.verdict === 'reliable' ? 'ok' : v.verdict === 'marginal' ? 'info' : 'error');
  }

  function styleValidation() {
    if (!valCrystal || !valDocked) return;
    const on = (id) => { const el = $(id); return !el || el.checked; };
    valCrystal.setStyle({}, on('#val-show-crystal') ? { stick: { radius: 0.17, color: '#fbbf24' } } : {});
    valDocked.setStyle({}, on('#val-show-docked') ? { stick: { radius: 0.22, colorscheme: 'cyanCarbon' }, sphere: { scale: 0.2, colorscheme: 'cyanCarbon' } } : {});
    valCrystal.setStyle({ elem: 'H' }, {});
    valDocked.setStyle({ elem: 'H' }, {});
    viewer.render();
  }

  // ── Run & poll ───────────────────────────────────────────────────────────
  function resetResults() { result = null; $('#results-panel').classList.add('hidden'); $('#contacts-panel').classList.add('hidden'); }

  async function run() {
    if (!receptor) return toast('Load a receptor first', 'error');
    const smiles = $('#lig-smiles').value.trim();
    if (!smiles && !ligMolblock) return toast('Provide a ligand', 'error');
    const chains = selectedChains(); if (!chains.length) return toast('Select at least one chain', 'error');
    const { c, s } = getBox();
    if (s.some((v) => v < 5 || v > 40)) return toast('Box edges must be between 5 and 40 Å', 'error');
    const btn = $('#run'); btn.classList.add('loading'); btn.innerHTML = '<span class="spinner"></span> Docking…';
    resetResults();
    clearValidation();   // a validation overlay and a docking pose cannot share the viewer
    $('#run-progress').classList.remove('hidden'); $('#run-progress > div').style.width = '2%';
    $('#run-log').classList.remove('hidden'); $('#run-log').textContent = '';
    $('#run-status').innerHTML = 'Submitting job…';
    try {
      const list = ligandList();
      const screening = list.length > 1 && !ligMolblock;
      const body = { receptor_pdb: receptor.text, chains, center: c, size: s, exhaustiveness: +$('#exh').value, num_modes: +$('#modes').value };
      if (screening) body.ligands = list;
      const wantConsensus = !!($('#consensus') && $('#consensus').checked && !$('#consensus').disabled);
      if (wantConsensus) body.consensus = true;
      // A signed assertion of this account's queue band. The docking host has
      // no database, so the API vouches for the plan and the browser carries
      // the ticket over. Absent or rejected, the host uses the free band, so
      // failing to get one costs a queue position and nothing else.
      try {
        const t = await api('/dock/ticket', { method: 'GET', timeout: 15000 });
        if (t && t.ticket) body.ticket = t.ticket;
      } catch (e) { /* free band; the job still runs */ }
      if (ligMolblock) body.ligand_molblock = ligMolblock;
      else if (!screening) body.ligand_smiles = smiles;
      const { job_id } = await api('/dock', { body, timeout: 120000, base: SB.DOCK_API, auth: false });
      job = job_id;
      const t0 = Date.now();
      while (true) {
        await SB.sleep(2000);
        const j = await api('/dock/' + job_id, { timeout: 60000, base: SB.DOCK_API, auth: false });
        $('#run-progress > div').style.width = j.progress + '%';
        $('#run-status').innerHTML = `<b style="color:#fff">${esc(j.message)}</b> <span class="muted">· ${Math.round((Date.now() - t0) / 1000)}s</span>`;
        $('#run-log').innerHTML = j.log.map((l) => `<div class="${l.includes('Error') ? 'err' : l.includes('Done') ? 'ok' : ''}">${esc(l)}</div>`).join('');
        $('#run-log').scrollTop = 1e6;
        if (j.status === 'done') {
          if (j.result && j.result.screen) {
            renderScreen(j.result);
            toast(`Screen complete: ${j.result.docked} docked`, 'ok');
          } else {
            showResults(j.result);
            toast('Docking complete', 'ok');
          }
          break;
        }
        if (j.status === 'error') { $('#run-status').innerHTML = `<span style="color:var(--red)">${esc(j.error)}</span>`; break; }
      }
    } catch (e) { $('#run-status').innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`; }
    finally { btn.classList.remove('loading'); btn.innerHTML = icon('play') + ' Run docking'; $('#run-progress').classList.add('hidden'); }
  }

  // ── Virtual screening (Phase 7.11) ───────────────────────────────────────
  // Several SMILES, one receptor preparation, one queue slot. The same box
  // and the same settings for every ligand, which is the only arrangement in
  // which a set of Vina scores can be compared with each other.
  const SCREEN_EXAMPLE = [
    'CC(=O)Oc1ccccc1C(=O)O',
    'CC(C)Cc1ccc(C(C)C(=O)O)cc1',
    'CN1C=NC2=C1C(=O)N(C)C(=O)N2C',
    'CC(=O)Nc1ccc(O)cc1',
    'OC(=O)c1ccccc1O',
  ];

  function ligandList() {
    const raw = ($('#lig-smiles').value || '').trim();
    if (!raw) return [];
    return raw.split(/[\n;]+/).map((l) => l.trim()).filter(Boolean);
  }

  function updateLigCount() {
    const n = ligandList().length;
    const el = $('#lig-count');
    if (!el) return;
    if (n <= 1) { el.textContent = ''; return; }
    el.textContent = `${n} ligands: this will run as a screen and return a ranked table`;
  }

  function renderScreen(r) {
    $('#results-panel').classList.remove('hidden');
    renderConsensus(null);
    const best = r.hits[0];
    $('#best').innerHTML =
      `<div class="muted" style="font-size:.72rem;text-transform:uppercase;letter-spacing:.12em">Best of ${r.docked}</div>`
      + `<div class="v" style="margin:6px 0">${fmt(best.affinity, 1)} <span style="font-size:1rem;color:var(--muted)">kcal/mol</span></div>`
      + `<div class="muted" style="font-size:.8rem;font-family:var(--mono);word-break:break-all">${esc(best.smiles)}</div>`;

    const rows = r.hits.map((h) => `<tr class="pose-row" data-screen="${h.rank}">
        <td>${h.rank}</td>
        <td class="mono" style="font-size:.74rem;max-width:230px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(h.smiles)}">${esc(h.smiles)}</td>
        <td class="num" style="color:#fff">${fmt(h.affinity, 1)}</td>
        <td class="num">${h.ligand_efficiency == null ? '–' : fmt(h.ligand_efficiency, 3)}</td>
        <td class="num">${h.heavy_atoms}</td></tr>`).join('');
    $('#pose-body').closest('.table-wrap').innerHTML =
      `<table class="table"><thead><tr><th>#</th><th>SMILES</th>
        <th class="num">kcal/mol</th><th class="num">LE</th><th class="num">Atoms</th>
      </tr></thead><tbody id="pose-body">${rows}</tbody></table>`;

    const failed = r.failures && r.failures.length
      ? `<div class="notice warn" style="margin-top:12px;font-size:.82rem">
           <b>${r.skipped} skipped.</b> ${esc(r.failures.slice(0, 3).map((f) => f.smiles + ': ' + f.reason).join(' · '))}
           ${r.failures.length > 3 ? ' and ' + (r.failures.length - 3) + ' more' : ''}</div>`
      : '';
    $('#consensus-result').innerHTML = failed
      + `<div class="panel" style="margin-top:14px"><div class="panel-body">
          <p class="text-2" style="font-size:.84rem;margin:0 0 9px;line-height:1.65">${esc(r.basis || '')}</p>
          <p class="muted" style="font-size:.79rem;margin:0;line-height:1.65">${esc(r.caveat || '')}</p>
        </div></div>`;

    // Clicking a row shows that ligand's pose in the viewer, like a pose row.
    result = { poses: r.hits.map((h) => ({ mode: h.rank, affinity: h.affinity,
                                           sdf: h.sdf, pdbqt: '', interactions: h.interactions })) };
    $$('[data-screen]').forEach((tr) => tr.addEventListener('click', () => {
      $$('.pose-row').forEach((x) => x.classList.remove('selected'));
      tr.classList.add('selected');
      showScreenPose(+tr.dataset.screen - 1, r);
    }));
    $$('[data-screen]')[0] && $$('[data-screen]')[0].classList.add('selected');
    showScreenPose(0, r);
  }

  function showScreenPose(i, r) {
    const h = r.hits[i];
    if (!h || !viewer) return;
    // The screen keeps one pose per ligand as SDF; there is no PDBQT to
    // colour by atom type, so the SDF goes straight into the viewer.
    if (poseModel) { try { viewer.removeModel(poseModel); } catch (e) { /* already gone */ } }
    poseModel = viewer.addModel(h.sdf, 'sdf');
    poseModel.setStyle({}, { stick: { radius: 0.17, colorscheme: 'cyanCarbon' } });
    viewer.render();
    const c = h.interactions || {};
    $('#contacts-panel').classList.remove('hidden');
    $('#pose-n').textContent = String(h.rank);
    $('#contacts').innerHTML =
      `<div class="muted" style="font-size:.8rem;margin-bottom:8px;font-family:var(--mono);word-break:break-all">${esc(h.smiles)}</div>`
      + ((c.residues || []).map((x) => `<span class="badge" style="margin:0 4px 4px 0">${esc(x.residue)}</span>`).join('')
         || '<p class="muted" style="font-size:.84rem;margin:0">No contacts recorded for this pose.</p>');
  }

  // ── Consensus docking ────────────────────────────────────────────────────
  // Two engines over identical inputs. The verdict is deliberately plain about
  // what agreement does and does not mean: a shared pose is evidence it is not
  // an artefact of one scoring function, and nothing more than that.
  const CONSENSUS_TONE = {
    agree: ['var(--green)', 'Engines agree'],
    partial: ['var(--amber)', 'Partial agreement'],
    disagree: ['var(--red)', 'Engines disagree'],
    'not measured': ['var(--muted)', 'Not measured'],
  };

  async function checkEngines() {
    const field = $('#consensus-field');
    const off = $('#consensus-off');
    if (!field) return;
    let d;
    try { d = await api('/dock/engines', { timeout: 20000, base: SB.DOCK_API, auth: false }); }
    catch (e) { return; }                 // offline: the status pill already says so
    if (d.consensus && d.consensus.available) { field.classList.remove('hidden'); return; }
    // Say why rather than hiding it silently: "where did the option go" is a
    // worse question than "this host does not have the second engine".
    off.classList.remove('hidden');
    off.textContent = (d.consensus && d.consensus.message)
      || 'A second docking engine is not installed on this host, so cross-checking is unavailable.';
  }

  function renderConsensus(c) {
    const host = $('#consensus-result');
    if (!host) return;
    if (!c) { host.innerHTML = ''; return; }
    if (!c.available) {
      host.innerHTML = `<div class="notice warn" style="margin-top:14px;font-size:.84rem">
        <b>The second engine did not run.</b> ${esc(c.error || '')} ${esc(c.note || '')}</div>`;
      return;
    }
    const [colour, label] = CONSENSUS_TONE[c.verdict] || CONSENSUS_TONE['not measured'];
    const rows = (c.engines || []).map((e) => `<tr>
        <td>${esc(e.name)}<div class="muted" style="font-size:.72rem">${esc(e.scoring || '')}${e.version ? ' · ' + esc(e.version) : ''}</div></td>
        <td class="num" style="color:#fff">${fmt(e.best_affinity, 1)}</td>
        <td class="num">${e.poses}</td></tr>`).join('');
    host.innerHTML = `
      <div class="panel" style="margin-top:14px"><div class="panel-body">
        <div class="row-between" style="align-items:baseline;margin-bottom:10px">
          <strong style="font-size:.9rem">Second opinion</strong>
          <span class="badge" style="color:${colour};border-color:${colour}">${esc(label)}</span>
        </div>
        <div class="row" style="gap:22px;flex-wrap:wrap;margin-bottom:12px">
          <div><div class="muted" style="font-size:.72rem;text-transform:uppercase;letter-spacing:.1em">Top poses apart</div>
            <div style="font-size:1.45rem;font-weight:700;color:${colour}">${
              c.top_pose_rmsd == null ? '&ndash;' : fmt(c.top_pose_rmsd, 2) + ' Å'}</div></div>
          <div><div class="muted" style="font-size:.72rem;text-transform:uppercase;letter-spacing:.1em">Second scoring function</div>
            <div style="font-size:1.45rem;font-weight:700">${esc(c.second_scoring || '?')}</div></div>
          ${c.affinity_gap == null ? '' : `<div><div class="muted" style="font-size:.72rem;text-transform:uppercase;letter-spacing:.1em">Score gap</div>
            <div style="font-size:1.45rem;font-weight:700">${fmt(c.affinity_gap, 2)} <span style="font-size:.85rem;color:var(--muted)">kcal/mol</span></div></div>`}
        </div>
        ${c.independent === false ? `<div class="notice warn" style="font-size:.82rem;margin-bottom:12px">
          <b>Both runs used the same scoring function.</b> This host has only smina's
          default, which is Vina's own, so this checks that the search is reproducible
          and is not a second opinion.</div>` : ''}
        <div class="table-wrap"><table class="table"><thead><tr>
          <th>Engine</th><th class="num">Best kcal/mol</th><th class="num">Poses</th>
        </tr></thead><tbody>${rows}</tbody></table></div>
        <p class="text-2" style="font-size:.84rem;margin:12px 0 0;line-height:1.6">${esc(c.why || '')}</p>
        <p class="muted" style="font-size:.78rem;margin:9px 0 0;line-height:1.6">${esc(c.caveat || '')}</p>
        <p class="muted" style="font-size:.76rem;margin:9px 0 0;line-height:1.6">${esc(c.basis || '')}</p>
      </div></div>`;
  }

  function kiText(dg) {
    const ki = Math.exp(dg / 0.5925);
    if (ki < 1e-9) return fmt(ki * 1e12, 1) + ' pM';
    if (ki < 1e-6) return fmt(ki * 1e9, 1) + ' nM';
    if (ki < 1e-3) return fmt(ki * 1e6, 1) + ' µM';
    return fmt(ki * 1e3, 1) + ' mM';
  }

  function showResults(r) {
    result = r; delete result.receptor_pdb;
    const best = r.poses[0];
    $('#results-panel').classList.remove('hidden');
    renderConsensus(r.consensus);
    $('#best').innerHTML = `<div class="muted" style="font-size:.72rem;text-transform:uppercase;letter-spacing:.12em">Best binding affinity</div><div class="v" style="margin:6px 0">${fmt(best.affinity, 1)} <span style="font-size:1rem;color:var(--muted)">kcal/mol</span></div><div class="muted" style="font-size:.8rem">≈ K<sub>i</sub> ${kiText(best.affinity)} at 298 K (rough estimate)</div>`;
    const min = Math.min(...r.poses.map((p) => p.affinity));
    $('#pose-body').innerHTML = r.poses.map((p, i) => `<tr class="pose-row ${i ? '' : 'selected'}" data-i="${i}"><td>${p.mode}</td><td class="num" style="color:#fff">${fmt(p.affinity, 1)}</td><td class="num">${fmt(p.rmsd_lb, 1)} / ${fmt(p.rmsd_ub, 1)}</td><td style="width:60px"><div class="aff-bar" style="width:${Math.max(8, p.affinity / min * 100)}%"></div></td></tr>`).join('');
    $$('.pose-row').forEach((tr) => tr.addEventListener('click', () => showPose(+tr.dataset.i)));
    showPose(0, true);
  }

  function showPose(i, zoom = false) {
    currentPose = i;
    $$('.pose-row').forEach((tr) => tr.classList.toggle('selected', +tr.dataset.i === i));
    if (poseModel) viewer.removeModel(poseModel);
    const p = result.poses[i];
    poseModel = p.sdf ? viewer.addModel(p.sdf, 'sdf') : viewer.addModel(p.pdbqt, 'pdbqt');
    poseModel.setStyle({}, { stick: { radius: 0.22, colorscheme: 'cyanCarbon' }, sphere: { scale: 0.22, colorscheme: 'cyanCarbon' } });
    poseModel.setStyle({ elem: 'H' }, {});
    styleReceptor();
    if (zoom) viewer.zoomTo({ within: { distance: 11, sel: { model: poseModel } } }, 700);
    viewer.render();
    const it = p.interactions;
    $('#contacts-panel').classList.remove('hidden');
    $('#pose-n').textContent = '#' + p.mode;
    $('#contacts').innerHTML = `<div class="stat-grid" style="grid-template-columns:repeat(3,1fr)"><div class="stat"><div class="v">${it.hbonds.length}</div><div class="k">H-bonds</div></div><div class="stat"><div class="v">${it.residues.length}</div><div class="k">Contact residues</div></div><div class="stat"><div class="v">${it.hydrophobic}</div><div class="k">C···C contacts</div></div></div>
      ${it.hbonds.length ? `<div class="label" style="margin-top:14px">Hydrogen bonds (≤ 3.5 Å)</div>${it.hbonds.map((h) => `<div class="lig-row"><span class="grow"><b>${esc(h.residue)}</b> <span class="muted">${esc(h.protein_atom)} ··· ${esc(h.ligand_atom)}</span></span><span class="mono" style="color:var(--amber)">${fmt(h.distance, 2)} Å</span></div>`).join('')}` : ''}
      <div class="label" style="margin-top:14px">Residues within 4 Å</div><div class="row" style="gap:5px">${it.residues.map((r) => `<span class="badge" title="min ${r.min_distance} Å">${esc(r.residue)}</span>`).join('') || '<span class="muted">none</span>'}</div>`;
  }

  function complexPDB() {
    const rec = receptor.text.split(/\r?\n/).filter((l) => l.startsWith('ATOM') && selectedChains().includes(l[21]));
    const AD = { A: 'C', NA: 'N', NS: 'N', OA: 'O', OS: 'O', SA: 'S', HD: 'H', HS: 'H' };
    const lig = result.poses[currentPose].pdbqt.split('\n').filter((l) => l.startsWith('ATOM') || l.startsWith('HETATM')).map((l) => {
      const t = l.slice(77, 79).trim(); const el = (AD[t] || t).toUpperCase();
      return 'HETATM' + l.slice(6, 17) + 'LIG L 999' + l.slice(26, 54) + '  1.00  0.00          ' + el.padStart(2);
    });
    return [...rec, 'TER', ...lig, 'END'].join('\n') + '\n';
  }

  // ── Init ─────────────────────────────────────────────────────────────────
  function init() {
    if (!window.$3Dmol) return setTimeout(init, 80);
    viewer = $3Dmol.createViewer($('#viewer'), { backgroundColor: '#070a12', antialias: true });
    // Wake the docking service early: free instances sleep when idle and take ~1 min to start.
    (async () => {
      const st = $('#run-status');
      st.innerHTML = '<span class="spinner" style="width:12px;height:12px"></span> Waking the docking engine…';
      for (let i = 0; i < 20; i++) {
        try { const r = await fetch(SB.DOCK_API + '/health', { cache: 'no-store' }); if (r.ok) { const h = await r.json(); st.innerHTML = h.docking ? ('<span style="color:var(--green)">●</span> Docking engine ready (AutoDock Vina' + (h.consensus ? ' + smina' : '') + ')') : '<span style="color:var(--red)">●</span> Docking engine unavailable'; checkEngines(); return; } } catch (e) { /* retry */ }
        await SB.sleep(5000);
      }
      st.innerHTML = '<span style="color:var(--amber)">●</span> Docking engine is not responding yet. You can still try running.';
    })();
    $('#run').innerHTML = icon('play') + ' Run docking';
    $('#save').innerHTML = icon('save') + ' Save';
    $('#upload').innerHTML = icon('upload');
    $('#rec-examples').innerHTML = RECEPTORS.map(([id, n]) => `<button class="chip" data-id="${id}" title="${n}">${id} · ${n}</button>`).join('');
    $$('#rec-examples .chip').forEach((c) => c.addEventListener('click', () => { $('#pdb-id').value = c.dataset.id; fetchPDB(c.dataset.id); }));
    $('#lig-examples').innerHTML = LIGANDS.map(([n, s]) => `<button class="chip" data-s="${esc(s)}">${n}</button>`).join('');
    $('#lig-smiles').addEventListener('input', updateLigCount);
    $('#lig-screen-example').addEventListener('click', () => {
      $('#lig-smiles').value = SCREEN_EXAMPLE.join('\n');
      ligMolblock = null;
      updateLigCount();
      previewLig();
    });
    $$('#lig-examples .chip').forEach((c) => c.addEventListener('click', () => { $('#lig-smiles').value = c.dataset.s; ligMolblock = null; $('#lig-source').innerHTML = ''; previewLig(); }));
    $('#fetch').addEventListener('click', () => fetchPDB($('#pdb-id').value));
    $('#pdb-id').addEventListener('keydown', (e) => { if (e.key === 'Enter') fetchPDB(e.target.value); });
    $('#upload').addEventListener('click', () => {
      const inp = SB.h('<input type="file" accept=".pdb,.ent" hidden>'); document.body.appendChild(inp);
      inp.addEventListener('change', async () => { const f = inp.files[0]; inp.remove(); if (f) loadReceptor(await SB.readFile(f), f.name); });
      inp.click();
    });
    $('#lig-smiles').addEventListener('input', () => { ligMolblock = null; $('#lig-source').innerHTML = ''; previewLig(); });
    ['cx', 'cy', 'cz', 'sx', 'sy', 'sz'].forEach((k) => $('#' + k).addEventListener('input', SB.debounce(drawOverlays, 150)));
    $('#exh').addEventListener('input', (e) => ($('#exh-v').textContent = e.target.value));
    $('#modes').addEventListener('input', (e) => ($('#modes-v').textContent = e.target.value));
    $$('#rec-style button').forEach((b) => b.addEventListener('click', () => { $$('#rec-style button').forEach((x) => x.classList.toggle('active', x === b)); styleReceptor(); viewer.render(); }));
    ['#show-box', '#show-het', '#show-site'].forEach((s) => $(s).addEventListener('change', () => { styleReceptor(); viewer.render(); }));
    $('#fit-box').addEventListener('click', () => receptor && setBox(receptor.info.center, [30, 30, 30]));
    $('#pick-center').addEventListener('click', () => {
      if (!receptor) return toast('Load a receptor first', 'error');
      picking = true; $('#pick-hud').classList.remove('hidden');
      viewer.setClickable({}, true, (atom) => { if (!picking) return; picking = false; $('#pick-hud').classList.add('hidden'); setBox([atom.x, atom.y, atom.z]); toast(`Box centred on ${atom.resn} ${atom.chain}${atom.resi}`, 'ok'); });
      viewer.render();
    });
    $('#pick-cancel').addEventListener('click', (e) => { e.preventDefault(); picking = false; $('#pick-hud').classList.add('hidden'); });
    $('#run').addEventListener('click', run);
    $('#validate').addEventListener('click', validate);
    $('#reset-view').addEventListener('click', () => { viewer.zoomTo(); viewer.render(); });
    $('#shot').addEventListener('click', () => { const a = document.createElement('a'); a.href = viewer.pngURI(); a.download = 'docking.png'; a.click(); });
    const dd = $('#results-panel [data-drop]');
    dd.querySelector('button').addEventListener('click', (e) => { e.stopPropagation(); dd.classList.toggle('open'); });
    $$('[data-dl]').forEach((a) => a.addEventListener('click', (e) => {
      e.preventDefault(); dd.classList.remove('open'); if (!result) return;
      const k = a.dataset.dl;
      if (k === 'sdf') download(result.poses.map((p) => p.sdf || '').join(''), 'poses.sdf', 'chemical/x-mdl-sdfile');
      if (k === 'pdbqt') download(result.poses.map((p, i) => `MODEL ${i + 1}\n${p.pdbqt}ENDMDL\n`).join(''), 'poses.pdbqt');
      if (k === 'complex') download(complexPDB(), `complex_pose${currentPose + 1}.pdb`, 'chemical/x-pdb');
      if (k === 'csv') download(SB.toCSV([['mode', 'affinity_kcal_mol', 'rmsd_lb', 'rmsd_ub', 'hbonds', 'contact_residues'], ...result.poses.map((p) => [p.mode, p.affinity, p.rmsd_lb, p.rmsd_ub, p.interactions.hbonds.length, p.interactions.residues.map((r) => r.residue).join(' ')])]), 'docking_scores.csv', 'text/csv');
    }));
    $('#save').addEventListener('click', () => {
      if (!result) return;
      const recText = receptor.pdbId ? null : (receptor.text.length < 5e6 ? receptor.text : null);
      if (!receptor.pdbId && !recText) toast('The uploaded receptor is too large to store; only the results will be saved', 'info');
      saveItem('docking', `${receptor.label} · ${fmt(result.poses[0].affinity, 1)} kcal/mol`,
        { pdb_id: receptor.pdbId, receptor_label: receptor.label, receptor_pdb: recText, chains: selectedChains(), result },
        `${receptor.label} · ${result.ligand_smiles} · best ${fmt(result.poses[0].affinity, 1)} kcal/mol`);
    });
    addEventListener('resize', () => viewer.resize());

    // Restore saved run or hand-off from another tool.
    (async () => {
      const id = SB.param('item');
      if (id) {
        try {
          const it = await SB.loadItem(id); const d = it.data;
          if (d.pdb_id) { $('#pdb-id').value = d.pdb_id; await fetchPDB(d.pdb_id); } else if (d.receptor_pdb) await loadReceptor(d.receptor_pdb, d.receptor_label || 'Saved receptor');
          if (receptor && d.chains) $$('[data-chain]').forEach((c) => (c.checked = d.chains.includes(c.dataset.chain)));
          $('#lig-smiles').value = d.result.ligand_smiles; previewLig();
          setBox(d.result.center, d.result.size);
          if (receptor) showResults(d.result);
        } catch (e) { toast(e.message, 'error'); }
        return;
      }
      const ho = SB.takeHandoff('docking');
      if (ho) {
        if (ho.smiles) $('#lig-smiles').value = ho.smiles;
        if (ho.molblock) { ligMolblock = ho.molblock; $('#lig-source').innerHTML = `<div class="notice info" style="margin-bottom:8px">Using 3D structure from ${esc(ho.name || 'another tool')}</div>`; }
        previewLig();
        toast('Ligand loaded. Now choose a receptor.', 'info');
      }
    })();
  }
  init();
})();
