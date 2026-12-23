# Candidate networks for 3-4 solid validations (search of 2026-12-18)

Criteria: (1) a published model with its own dynamics, not our construction; (2) the published equations
split into a chain of at least two feedback modules (SCC depth >= 2) with no edge back up, in a condition the
paper itself simulates; (3) SCCs of 2-10 genes; (4) ideally continuous Hill-type kinetics with published
parameters, so the comparison is not Boolean vs ODE.

Few published biological models meet all four. Most continuous models either close a global feedback loop
(one SCC) or use rate laws outside the product-Hill class.

## Shortlist

| Network | Source | SCC chain | Dynamics published | Fit to our model class | Status |
| --- | --- | --- | --- | --- | --- |
| Myeloid progenitors | Krumsiek et al. 2011, PLoS ONE 6:e22649 | 8 -> 3 as published, no inputs | Boolean only; 6 fixed points | All 11 rules threshold; Hill parameters must be generated | Keep |
| EMT core unit [miR-34/SNAIL] -> [miR-200/ZEB] | Lu, Jolly, Levine, Onuchic, Ben-Jacob 2013, PNAS 110:18144 | 2 modules (about 3 species each), one-way when the ZEB -> miR-34 fold change is 1, a case the paper simulates (Fig. 5B) | Continuous ODE with parameters (SI); driver monostable, ZEB/miR-200 tristable (E, E/M, M) vs signal; bifurcation diagrams | Transcription by shifted Hill (our form); miRNA translational terms are not product-Hill and need a reduction | Needs SI (pnas.org refused automated access) |
| Drosophila gap genes | Papatsenko & Levine 2011 (already in the paper, `compositions.py`) | {Hb, Kni} -> {Kr, Gt} | Continuous Hill model | In class | Keep |
| Toggle switch (positive control) | Gardner, Cantor, Collins 2000, Nature 403:339 | Single 2-gene SCC | Fitted Hill parameters; 2 stable + 1 saddle | In class (F -> 0, non-integer exponents rounded) | Needs parameter values from the paper |

## Checked and rejected

| Network | Reason |
| --- | --- |
| T cells 2013, lymphopoiesis 2015/2025 (Mendoza group) | Published wild type is one 26-35-gene SCC; depth >= 2 only under cytokine neutralisation, which is our construction |
| Tian, Zhang, Xing 2013, Biophys J 105:1079 (TGF-beta EMT) | One SCC: autocrine loop miR-200 -| TGF-beta -> SNAIL, plus ZEB -| miR-34 and SNAIL -| miR-200 cross-links; additive denominators |
| Chickarmane & Peterson 2008, PLoS ONE 3:e3478 (ES / TE / endoderm) | One SCC (Gcnf -| Oct4, Oct4-Cdx2 and Nanog-Gata6 loops); thermodynamic rate laws |
| Zhou, Brusch, Huang 2011, PLoS ONE 6:e14752 (pancreas) | Called hierarchical, but MafA, Pax4, Pax6 feed back into Pdx1 and an artificial Maturity node closes a loop to Hnf6 |
| RACIPE circuits (Huang et al. 2017, PLoS Comput Biol 13:e1005456) | Same equation form as ours, but no one-way-coupled circuit is reported; results are ensembles, not one network |
| Stem-cell chain in the earlier GNN repo (`real_grn/stem_cell_params.py`) | Assembled from database edges, not a published dynamical model |

## Decision (2026-12-18)

Keep Krumsiek 2011 (8 -> 3). Search further for chains with 5-7-gene SCCs.

## 5-7-gene SCC chains among the 84 processed Biodivine networks (`work/real/networks`)

SCC chains computed from `adj.npy` after the repo's reduction. Names ending `_b1`, `_b2`, ... are one
multi-valued Boolean variable split into levels, so such SCCs contain fewer real genes than their size.

| Network | Chain (multi-gene SCCs) | Kind | Verdict |
| --- | --- | --- | --- |
| bbm237 colorectal tumorigenesis reversion switch (17 genes) | {CDX2, MYC, SMARCA4} -> {SREBF1, YY1} -> {DDIT3, FOSL2, FOXO3, JUN, KLF5, NFIL3, RELB} | All transcription factors; likely Shin et al. 2025 Adv Sci (REVERT), Boolean GRN inferred from single-cell data | Best GRN candidate; inferred, not curated; check source |
| bbm036 HCC1954 breast cell line (16) | {ERBB1, ERBB2, ERBB3, ERK1/2, MEK1/2, PDK1, PLCg} -> {AKT, mTOR, p70S6K} | Signalling (phosphorylation), trained on RPPA data | Signalling, not transcription |
| bbm098 macrophage polarization extended (42) | {EGF, IL10, IL10R, IRF5, STAT3, STAT5, TNFa} and {IFNgR, SOCS1, STAT1} -> {IL1R, IL1b, NF-kB} | Cytokine / signalling | Mixed; weak |
| bbm149 AGS cell fate decision (14) | {AKT, ERK, MEK, PI3K, TAK1, p38a} -> {Prosurvival_b1-3}, {Antisurvival_b1-3} | Signalling; downstream SCCs are split readouts | Reject |
| bbm167 Drosophila mesoderm (57) | {E_S, Stat92E, Tin_b1-2, Twi_b1-2} -> {Bap_b1-3, Bin_b1} | GRN, but about 4 real genes upstream | Small after merging levels |
| bbm015 neurotransmitter signalling (16) | {COMT, Dopamine} -> {Calcineurin, Calcium, DARPP32, Glutamate receptor, PP1} | Signalling | Reject |
| bbm270 preeclampsia (30), bbm219 Wnt/PI3K/AKT (84), bbm215 mTOR (67), bbm175 sea urchin (41) | 7-, 8-, 5- and 7-gene SCCs in chains | Disease maps / complexes; sea urchin SCC is split levels | Reject |
| bbm069 iron acquisition (22), bbm056 IGVH CLL (91) | 10 -> 5, 10 -> 2 | Root at the 10-gene limit | Out of the 5-7 range |

## Background check of the two proposed validations (2026-12-18)

### Krumsiek 2011 (bbm177): qualifies

- Wiring: candidate interactions from the Bibliosphere text-mining tool, then "we manually interpreted the
  respective papers"; only interactions "reported for adult murine cells during myeloid differentiation";
  each rule has justifications and references (Table 1, Text S1).
- The authors flag two interactions as possibly indirect: down-regulation of C/EBPa by GATA-1/FOG-1/SCL, and
  Gfi-1 -| EgrNab (proposed as direct by Laslo et al.).
- Paper: "11 transcription factors and 28 regulatory interactions"; the functional graph of the rules has
  30 edges (report §3). To reconcile against Table 1.
- Support: published knockout phenotypes (PU.1, GATA-1) and microarray data (E-GEOD-6506, E-GEOD-8407). No new
  wet-lab experiments in the paper.
- Parameters: none; Boolean only, no ODE version in the paper.
- Hill ground truth: possible. All 11 rules are linear-threshold, so a product-Hill model reproduces the
  logic exactly in the saturated limit (`validate.py build` already does this). The earlier build drew
  parameters outside the training prior (AUDIT.md §3); regenerate inside it.

### Colorectal reversion switch, Shin et al. 2025 (bbm237): qualifies (decision 2026-12-18)

Decision: data-derived wiring (scRNA-seq) counts as experimental. Checks of the Biodivine rules
(`model.bnet`, 17 genes, exhaustive):

- SCC chain {CDX2, MYC, SMARCA4} -> {SREBF1, YY1} -> {DDIT3, FOSL2, FOXO3, JUN, KLF5, NFIL3, RELB}
  (3 -> 2 -> 7). It is unchanged when every self-loop is removed, so it does not depend on the added
  self-activations. Self-loops: BHLHE40, CDX2, DDIT3, FOXO3, KLF6, RELB, YY1.
- All edges monotone; every rule has a linear-threshold form, so no surrogate rules are needed.
- 31 Boolean fixed points (exhaustive over 2^17 states); 15 distinct patterns on the 12 chain genes. The
  paper reports 8 point attractors + 1 cycle from 1000 random initial states (synchronous update), a sample.
  The multiplicity comes mostly from self-loop latches (DDIT3, RELB) and the side genes BHLHE40/KLF6, which
  decouple once YY1 represses JUN and KLF5.
- Side genes outside the chain: BHLHE40, KLF6 (self-loop latches), MAFF, NFIA (on the path MYC -> NFIA ->
  SREBF1), KLF4 (read-out).

Original assessment (kept for the record):

- Wiring is inferred, not experimental: SCENIC backbone from single-cell RNA-seq of patient-derived organoids,
  signs from Spearman correlation, edges below |rho| = 0.7 removed, and "if a node lacks any activation input,
  self-activation was added".
- Rules fitted with Z3 to binarised pseudotime expression; no individual edge validated. The experiment
  (USP7 inhibitor P22077 on organoids) tests a downstream prediction, not the network.
- Biodivine "repaired" three edges (NFIL3 -> DDIT3, MAFF -> KLF6, SREBF1 -> NFIA set non-essential).
- Self-loops on CDX2, RELB, YY1, DDIT3, BHLHE40, KLF6 are mostly the added self-activations, so the
  3 -> 2 -> 7 SCC chain is partly a modelling artefact.

### Also checked

- Bonzanni et al. 2013 (bbm271, HSC network, ChIP-seq-based wiring): experimentally strong, but all 11 genes
  form one SCC (ERG/FLI1/GATA2/SCL loops with ETO2, HHEX, ZFPM1, SMAD6, RUNX1, PU.1, GATA1 feeding back).
- LM-Merger 2025 (bbm274, Bonzanni + Krumsiek, 18 genes): automatic merge; produces rules such as
  PU.1 = ... & !PU.1 and GATA2 = !GATA2 & ...; not usable.

## Inputs needed from us

- Lu et al. 2013 SI Appendix (sections 3, 4, 6: equations and parameters): download with Purdue access.
- Gardner et al. 2000 figure-legend parameter values.
