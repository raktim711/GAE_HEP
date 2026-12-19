# Paper outline (arXiv)

A section-by-section plan for the paper, built from `results/PAPER_CONTEXT.md` and `paper/results_draft.md`.
Every section lists its sources, figures and the claims it may make. The claims come from section 7 of
PAPER_CONTEXT.md, and nothing goes beyond them.

**Framing.** This outline follows framing A of PAPER_CONTEXT.md §8 ("fit quality, not architecture, on the signal
where encoders differ"), because the evidence supports it best. Framing B (a controlled graph-vs-set study that
reports the pre-registered verdicts) uses the same sections in a different order: lead with §6.1 and the verdict
table, and put §6.2 after them. Only the title, abstract, introduction and conclusions change between the two.
**Choose a framing before writing the introduction.**

**Working title (A).** *Background fit, not message passing, drives unsupervised anomaly detection with
permutation-invariant jet autoencoders*. Alternative for B: *Do graphs help unsupervised anomaly detection? A
controlled comparison of seven permutation-invariant jet encoders.*

**Length.** About 12–16 pages plus appendices, in a journal style such as SciPost Physics or EPJ C. The figures are
already made at final print size: 7.0 in for double column, 3.4 in for single column.

---

## Abstract (about 200 words)
Write it last. It should cover:
1. The question: does the encoder's interaction step help unsupervised detection on signals nobody tuned on?
2. The setup: one energy-flow autoencoder with seven encoders, a frozen protocol, LHC Olympics R&D and black boxes.
3. The main result: background fit explains 95 % of the 3-prong AUC variance, and there is no detectable gain from
   message passing or attention at equal fit (limits +0.022 / ±0.005).
4. Black boxes: BB1 is detected about as well as jet mass alone, and the BB3 quark-dijet mode is missed.
5. IRC robustness: exact for collinear splits; the energy-weighted interactions are robust to soft emissions.

## 1. Introduction (1–1.5 pages)
- Anomaly detection at the LHC; autoencoders on constituents; the common assumption that graphs and attention give
  better jet representations.
- The gap: unsupervised detection under controlled conditions with untuned signals has not been tested.
- What we do (the bullets of PAPER_CONTEXT §1). State the main result up front in one paragraph.
- Origin: the AIMS HLT graph autoencoder and its collapse on complete graphs. Keep this to one sentence that points
  to Appendix C.
- Sources: PAPER_CONTEXT §1, §8.

## 2. Related work (0.5–1 page)
- Autoencoders and IRC-safe graph autoencoders (Atkinson et al.), subjet-graph autoencoders on LHCO (Araz et al.),
  optimal-transport embeddings (Cai, Bhargava, Nachman), and foundation models (OmniLearn, OmniLearned).
- Weakly supervised and density methods (CATHODE, CWoLa, ANODE, "Back To The Roots"). These set the regime this
  paper does not compete in (max SIC 15–50).
- Architectures: Deep Sets, EFN, EdgeConv/DGCNN, ParticleNet, Set Transformer, and Wagstaff et al. on the limits of
  sum decomposition.
- **Verify every arXiv ID and author list on arXiv or INSPIRE before citing** (PAPER_CONTEXT §10).

## 3. Data (0.5 page)
- R&D dataset: background, 2-prong and 3-prong signals, generators, jets, constituents (50, or 100 in E3), and the
  seeded splits with their hashes.
- Black boxes 1–3 with the table of PAPER_CONTEXT §2. Note D4: BB3's dijet mode generates quarks, not gluons.
- The 2-prong signal is for tuning only and is never used as evidence. Say this here and repeat it in §6.
- Sources: PAPER_CONTEXT §2, STUDY_PROTOCOL.

## 4. Method (1.5–2 pages)
- **4.1 Energy-flow autoencoder:** per-jet VAE, latent size 4, set decoder, energy MMD (an IRC-safe kernel loss) and
  the two-jet event score (`prod`).
- **4.2 The seven encoders:** a 2×3 design (interaction: none / local graph / attention; IRC-safe or not) plus the
  complete-graph GCN control. Add a small table with inputs, pooling and IRC status, using the colour and marker
  encoding of `paper/figures/CAPTIONS.md`.
- **4.3 Training recipe:** shared across encoders; tuned for EdgeConv on 2-prong (a limitation, §8).
- **4.4 Protocol:** hypotheses H1–H5 and the decision rules, frozen before any study run. Deviations D1–D9 go to
  Appendix A.
- **4.5 Metrics:** AUC in the signal window, max SIC (with at least 50 background events past the cut), 1/ε_B,
  m_jj sculpting (JSD) and the IRC probes.
- Sources: PAPER_CONTEXT §3, STUDY_PROTOCOL, `src/gaehep/models`.

## 5. Baselines (0.3 page, or merge into §6.1)
- Single observables (m_J, τ21, τ32 computed from constituents; D3) and the density baselines.
- Source: `results/study/fix_table.md`.

## 6. Results (5–7 pages)
- **6.1 Main comparison.** Fig. 1. Encoders on 3-prong, BB1 and BB3 against the baselines, plus the verdict table
  of results_draft §3.
  - Claim: interactions help on 3-prong and hurt on BB1, and the verdicts are inconclusive (H1, H2a).
- **6.2 Background fit explains most of the 3-prong differences.** Fig. 2 and Fig. 3.
  - 95 % of the variance (leave one out); within a configuration, ρ = −0.71.
  - The training-length curves.
  - The direction of the effect depends on the signal: it helps 3-prong and hurts BB1.
  - Do **not** claim that the curve predicts the black boxes (R² 0.23 / −0.85).
- **6.3 Contrasts at equal fit.** Fig. 4. There is no detectable interaction gain; quote the limits.
  - Width and pooling cost detection at equal fit.
  - State that this is post hoc and conditions on a mediator.
- **6.4 Where the IRC-safe edge comes from.** No new figure; use results_draft §2.2.
  - The edge comes from the encoder side (direction-only inputs, and EWMP's radius graph), not from IRC safety or
    the pooling.
- **6.5 IRC safety in practice.** Fig. 5.
  - Collinear robustness is exact.
  - Soft robustness holds for EWMP and energy-weighted attention, not for EFN.
- **6.6 Black boxes.** Fig. 6.
  - BB1 is detected at the level of jet mass. Within an architecture, a worse fit makes the score more mass-like,
    which explains the BB1 trend (D9 numbers).
  - The bump hunt gives at most 0.8–1.4σ global after the look-elsewhere effect: say "detected at the AUC level",
    not "found".
  - BB3: every encoder ranks the signal below the background in the window (AUC 0.46–0.48) because the quark-dijet
    mode looks more ordinary than QCD. The trijet mode is detected (jet AUC ≈ 0.71) but only 137 of its events fall in
    the window. This is not a generator shift.
- **6.7 Collapse control (H3).** The complete-graph GCN collapses: it is lowest on 3-prong, and its latent space
  loses substructure (τ21 probe R² 0.24 against 0.50–0.61 for the other encoders).
- Sources: results_draft §1–6, PAPER_CONTEXT §4 and §7, `results/study/audit_followup.md`.

## 7. Discussion (1 page)
- What "fit quality, not architecture" means in practice: report the background fit next to every unsupervised
  AUC, and compare architectures at matched fit.
- Why a better fit can hurt a signal such as BB1: the score becomes less mass-like.
- Where graphs could still matter: weak supervision, event-level embeddings, and larger training budgets.

## 8. Limitations (0.5 page)
Use PAPER_CONTEXT §9 as is:
- the recipe was tuned on EdgeConv and 2-prong;
- fit quality is post hoc, not an intervention (see "Evidence still to add");
- few signal events in the windows (512 for BB1, 137 for the BB3 trijet mode);
- Pythia signals only, and BB2 is the only generator change;
- 3 seeds in E2–E5;
- jet-level only;
- no weakly supervised comparison.

## 9. Conclusions (0.3 page)
Three or four sentences that match the abstract, and no new claims.

## Appendices
- **A. Protocol and deviations D1–D9:** a short table, linked to `docs/STUDY_PROTOCOL.md`.
- **B. Ablations (H5):** width, pooling and 30 constituents (results_draft §7, `study/ablations.md`).
- **C. From the AIMS model to this study:** the collapse of GCN, GIN and GAT on complete graphs (RESULTS.md §3,
  with the numerical demonstration), the development history and the inverted constituent-level detectors (RESULTS.md
  §4). Keep it short; it motivates the design.
- **D. 100 constituents and seed stability:** E3 (`study/study_n100_table.md`). If the Kaggle seed study
  (`notebooks/kaggle_irc100_seeds.ipynb`) is finished, add its result here.
- **E. Reproducibility:** repository, frozen splits (hashes), configs, `make` targets, the hardware used (CPU and
  Kaggle T4), and the archive commit of the checkpoints.

---

## Evidence still to add (before submission)
1. **Vary the fit at fixed architecture by design** (learning rate, training-data size). This turns §6.2 from post
   hoc into an intervention and is the strongest addition for framing A (PAPER_CONTEXT §8).
   - The Kaggle seed study varies the training length and tops up badly fitted seeds for one model (IRC-safe,
     100 constituents). It is a first piece of this, on 2- and 3-prong only.
2. **The black-box checks of `docs/F2_SESSION.md`:** E5 on BB1 and BB3, a blind BB1 scan, the BB2-trained null and
   BB1 at fixed jet masses. These need Zenodo access, so run them on Kaggle.
3. **Re-verify every reference** and every number against the committed tables just before submission.

## Figure plan
| figure | section | status |
|---|---|---|
| Fig. 1 AUC by encoder | 6.1 | done (`paper/figures`) |
| Fig. 2 AUC vs fit | 6.2 | done |
| Fig. 3 training length | 6.2 | done |
| Fig. 4 equal-fit contrasts | 6.3 | done |
| Fig. 5 IRC robustness | 6.5 | done |
| Fig. 6 BB3 modes | 6.6 | done (single column) |
| encoder table | 4.2 | to make |
| fit-by-design figure | 6.2 or App. D | after the new runs |
