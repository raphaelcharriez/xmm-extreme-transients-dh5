# Two Unreported Extreme Extragalactic X-Ray Transients in 5XMM-DR15

Reproducible pipeline, verified multi-mission data products, EPIC-PN spectral measurements, and RNAAS LaTeX manuscript for two previously undocumented extreme extragalactic X-ray transients discovered in a blind full-archive inter-epoch search of `5XMM-DR15`:

1. **`5XMM J103947.8-084807`** (`2MASX J10394784-0848062`, Abell 1069, $z_{\rm spec}=0.062617$): 15-year four-observatory (`XMM-Newton` + `SRG/eROSITA eRASS1` + `AllWISE/NEOWISE-R` + `ZTF DR22`) turn-on, three repeating ~2.0-2.4 yr MIR flares, and synchronized $51.8\times$ ($26.6\sigma$) unabsorbed X-ray / $\Delta W2 = +0.76$ mag ($>25\sigma$) torus / blue-disk intrinsic changing-look shut-off.
2. **`5XMM J235116.4-260109`** (Abell 2667 field): $1{,}932\times$ ($52.3\sigma$) supersoft outburst ($9{,}481$ PN + $2{,}203$ MOS2 counts, $98.9\% < 2$ keV, $E_{\rm med}=0.57$ keV, steady aperiodic $F_{\rm var}=0.21$ over 123 ks) plunging $>128\times$ in 6.8 months, localized to optically dark sky ($g > 25.49$ AB, $F_X/F_{\rm opt} > 1{,}600$) offset $4.27^{\prime\prime}$ from a faint red galaxy.

## Contents
- `rnaas_paper4.tex`, `rnaas_paper4.bib`: Strict RNAAS (`aastex631`) manuscript.
- `fig1_dh5_transients.png`: 300-dpi six-panel discovery figure.
- `dh5_interepoch_scan.py`, `paper4_deep_verify.py`, `make_paper4_figure.py`: Verification & plotting code.
- `paper4_verified_data.json`, `paper4_epic_pn_spectra.json`, `dh5_discovery_summary.json`: Verified measurements & sibling controls.
