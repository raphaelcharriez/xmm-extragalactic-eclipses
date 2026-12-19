# Two Unreported Extragalactic X-Ray Occultations in 5XMM-DR15: Data & Code Release

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25418321.svg)](https://doi.org/10.5281/zenodo.25418321)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Permanent Zenodo Archive: **[10.5281/zenodo.25418321](https://doi.org/10.5281/zenodo.25418321)** | GitHub: **[raphaelcharriez/xmm-extragalactic-eclipses](https://github.com/raphaelcharriez/xmm-extragalactic-eclipses)**


This archive accompanies the Research Note of the AAS:

> **R. Charriez (2026)**, *"Two Unreported Extragalactic X-Ray Occultations in 5XMM-DR15: A Multi-Mission Eclipsing ULX in NGC 4449 and a One-Off Double-Trough Event in NGC 2403"*

![Multi-Mission Extragalactic Occultations](paper/fig1_extragalactic_eclipses.png)

## Key Findings
1. **Blind 3-Camera (`PN + MOS1 + MOS2`) Search across 1,281 Clean Imaging-Mode `5XMM-DR15` Observations:** Uses exact exposure-weighted count-level Poisson rebinning retaining valid exposed zero-count (`RATE=0, ERROR=0, FRACEXP>=0.80`) eclipse bins, blindly recovering NGC 55 ULX, IC 10 X-1, NGC 247 ULX-1, NGC 300 X-1, M94 ULX, M31 dipping LMXB J004232, M51 ULX-7, and four QPEs (`eRO-QPE1/2/4`, `RX J1301.9+2747`).
2. **Multi-Mission Eclipsing ULX in NGC 4449 (`5XMM J122817.8+440633` / `2CXO J122817.8+440634`, `d = 4.2 Mpc`):**
   - *XMM-Newton* `ObsID 0824450801` (2018-05-12): Symmetric `10.7 ks` 3-camera trapezoid eclipse (`Δχ² = 736.6`, `78–83%` drop across `1–12 keV`, `35%` in `0.5–1.0 keV`), all 4 same-CCD siblings flat.
   - *Chandra* `ObsID 10875` (2009-03-07, `0.5"` PSF, `r <= 2.5"`): Independent `87.2%` hard-band (`2–7 keV`) eclipse egress while retaining `60.7%` of `0.5–1.2 keV` flux (`20` cts vs `0.62` bkg), proving an un-eclipsed `< 50 pc` soft ULX nebula/wind around the eclipsing compact accretor!
3. **One-Off Achromatic Double-Trough Occultation in NGC 2403 (`5XMM J073655.6+653540` / `2CXO J073655.5+653540`, `d = 3.2 Mpc`):**
   - Rock-steady across all 5 archival *Chandra* epochs and 8 other *XMM-Newton* epochs over 20 yr (`>120 ks`), then underwent a `Δχ² = 671.8` (`80–95%` primary core drop, achromatic across `0.2–12 keV`) double-trough occultation on 2021-04-23 (`ObsID 0870870801`), with same-CCD sibling `NGC 2403 X-1` flat to `-0.3%`.

## Contents
- `paper/`: Strict RNAAS manuscript (`rnaas_paper2.tex`, `references.bib`), 300-dpi publication `fig1_extragalactic_eclipses.png`, and deep forensic diagnostic figures.
- `data/`: Blind control verification (`control_verification_v2.json`), 7-gate vetting bundle (`vetted_hits.json`), trapezoid & 5-band fits (`top2_eclipsers_forensics.json`), referee audit (`referee_audit_top2.json`), and `HECATE` `d <= 40 Mpc` expansion results (`hecate_40mpc_results.jsonl`).
- `code/`: Reproducible Python 3.12 scripts (`xmm_dip_scan.py`, `xmm_dip_vet.py`, `xmm_deep_forensics.py`, `xmm_referee_audit.py`, `xmm_hecate_expand.py`, `make_paper2_figure.py`).
