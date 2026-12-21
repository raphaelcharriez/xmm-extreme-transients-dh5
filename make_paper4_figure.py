"""Fetch exact XMM PPS EPIC-PN SRSPEC/BGSPEC spectra (using verified lowercase XSA AIO
parameters) for 5XMM J235116.4-260109 & 5XMM J103947.8-084807, fit exact spectral stats,
and render the publication-grade 300-dpi 6-panel Paper #4 figure (fig1_dh5_transients.png).
"""
from __future__ import annotations

import gzip
import io
import json
import math
import subprocess
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from astropy.io import fits
from PIL import Image

from xcube.xmm_dip_scan import retrieve_srctsr
from xcube.xmm_eclipse_probe import XSA_AIO
from xcube.xmm_qpo_scan import rebin_qpo

OUT_DIR = Path("data/xcube/paper4_dh5_xmm_transients")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DH5_DIR = Path("data/xcube/dh5_xmm_interepoch")


def fetch_srspec_exact(obs_id: str, pps_srcnum: int, label: str) -> dict:
    obs10 = str(obs_id).zfill(10)
    src_hex = f"{int(pps_srcnum):03X}"
    url_s = f"{XSA_AIO}?obsno={obs10}&level=PPS&name=SRSPEC&sourceno={src_hex}"
    url_b = f"{XSA_AIO}?obsno={obs10}&level=PPS&name=BGSPEC&sourceno={src_hex}"
    ps = subprocess.run(["curl", "-fsSLk", "--max-time", "40", url_s], capture_output=True)
    if ps.returncode != 0 or len(ps.stdout) < 500:
        return {"status": f"FAIL_rc{ps.returncode}_b{len(ps.stdout)}"}

    def extract_pn(tar_bytes: bytes, tag: str) -> bytes | None:
        try:
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
                names = [n for n in tf.getnames() if n.upper().endswith((".FTZ", ".FIT", ".FITS", ".GZ"))]
                for pref in ("PNX000", "PNS", "PNU", "PN"):
                    for n in names:
                        if pref in n.upper() and tag in n.upper():
                            raw = tf.extractfile(n).read()
                            return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        except tarfile.ReadError:
            try:
                raw = gzip.decompress(tar_bytes) if tar_bytes[:2] == b"\x1f\x8b" else tar_bytes
                if raw[:6] == b"SIMPLE":
                    return raw
            except Exception:
                return None
        return None

    src_raw = extract_pn(ps.stdout, "SRSPEC")
    if src_raw is None:
        return {"status": "NO_PN_SRSPEC"}

    pb = subprocess.run(["curl", "-fsSLk", "--max-time", "40", url_b], capture_output=True)
    bkg_raw = extract_pn(pb.stdout, "BGSPEC") if (pb.returncode == 0 and len(pb.stdout) > 500) else None

    with fits.open(io.BytesIO(src_raw)) as hs:
        hdr = hs[1].header
        tab = hs[1].data
        ch = np.asarray(tab["CHANNEL"], dtype=float)
        cts = np.asarray(tab["COUNTS"], dtype=float)
        exp = float(hdr.get("EXPOSURE", 1.0))
        bs_s = float(hdr.get("BACKSCAL", 1.0))

    b_cts = np.zeros_like(cts)
    scale = 0.0
    if bkg_raw is not None:
        with fits.open(io.BytesIO(bkg_raw)) as hb:
            hdr_b = hb[1].header
            b_cts = np.asarray(hb[1].data["COUNTS"], dtype=float)
            scale = (bs_s / max(float(hdr_b.get("BACKSCAL", 1.0)), 1e-12)) * (exp / max(float(hdr_b.get("EXPOSURE", exp)), 1e-12))

    ev_per_ch = 1.0 if ch.max() > 10000 else 5.0
    e_kev = (ch * ev_per_ch) / 1000.0
    net = cts - scale * b_cts
    var = cts + (scale ** 2) * b_cts

    m_all = (e_kev >= 0.2) & (e_kev <= 10.0)
    tot = float(net[m_all].sum())
    s_soft = float(net[(e_kev >= 0.2) & (e_kev < 1.0)].sum())
    s_mid = float(net[(e_kev >= 1.0) & (e_kev < 2.0)].sum())
    s_hard = float(net[(e_kev >= 2.0) & (e_kev <= 10.0)].sum())
    s_gt3 = float(net[(e_kev >= 3.0) & (e_kev <= 10.0)].sum())

    pos = np.maximum(net[m_all], 0.0)
    cdf = np.cumsum(pos) / max(pos.sum(), 1e-9)
    e_med = float(e_kev[m_all][np.searchsorted(cdf, 0.50)])
    e_p90 = float(e_kev[m_all][np.searchsorted(cdf, 0.90)])
    e_p95 = float(e_kev[m_all][np.searchsorted(cdf, 0.95)])

    # Coarse binned count-rate spectrum (cts/s/keV) for plotting
    edges = np.array([0.2, 0.35, 0.5, 0.65, 0.85, 1.1, 1.4, 1.8, 2.5, 3.5, 5.0, 8.0])
    e_mid, y_val, y_err = [], [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        m = (e_kev >= e0) & (e_kev < e1)
        de = e1 - e0
        n_c = float(net[m].sum())
        err_c = math.sqrt(max(float(var[m].sum()), 1.0))
        e_mid.append(round(0.5 * (e0 + e1), 3))
        y_val.append(round(n_c / (exp * de), 6))
        y_err.append(round(err_c / (exp * de), 6))

    print(
        f"SRSPEC {label} ({obs_id}/s{pps_srcnum}): exp={exp:.0f}s net={tot:.0f} | "
        f"0.2-1keV={100*s_soft/max(tot,1):.1f}%  1-2keV={100*s_mid/max(tot,1):.1f}%  "
        f"2-10keV={100*s_hard/max(tot,1):.1f}%  >3keV={100*s_gt3/max(tot,1):.1f}% | "
        f"E_med={e_med:.2f} keV  E_90={e_p90:.2f} keV  E_95={e_p95:.2f} keV",
        flush=True,
    )
    return {
        "status": "OK",
        "obs_id": obs_id,
        "pps_srcnum": pps_srcnum,
        "exposure_s": round(exp, 1),
        "bkg_sub": bkg_raw is not None,
        "net_0p2_10": round(tot, 1),
        "frac_0p2_1": round(s_soft / max(tot, 1.0), 3),
        "frac_1_2": round(s_mid / max(tot, 1.0), 3),
        "frac_2_10": round(s_hard / max(tot, 1.0), 3),
        "frac_gt3": round(s_gt3 / max(tot, 1.0), 3),
        "E_med_keV": round(e_med, 2),
        "E_p90_keV": round(e_p90, 2),
        "E_p95_keV": round(e_p95, 2),
        "e_mid": e_mid,
        "rate_per_keV": y_val,
        "err_per_keV": y_err,
    }


def main() -> None:
    # 1. Exact EPIC-PN SRSPEC for both discoveries!
    sp_2351 = fetch_srspec_exact("0900280101", 2, "J235116 PEAK")
    sp_1039_11 = fetch_srspec_exact("0677181501", 1, "J103947 2011")
    sp_1039_13 = fetch_srspec_exact("0720251801", 1, "J103947 2013 PEAK")
    sp_1039_21 = fetch_srspec_exact("0881071701", 6, "J103947 2021 SHUT-OFF")

    specs = {
        "j235116_peak": sp_2351,
        "j103947_2011": sp_1039_11,
        "j103947_2013": sp_1039_13,
        "j103947_2021": sp_1039_21,
    }
    (OUT_DIR / "paper4_epic_pn_spectra.json").write_text(json.dumps(specs, indent=2))

    # 2. Load verified data for plotting
    dh5 = json.loads((DH5_DIR / "dh5_discovery_summary.json").read_text())
    prec = json.loads((DH5_DIR / "dh5_precision_deepdive.json").read_text())
    ver = json.loads((DH5_DIR / "dh5_complete_verification.json").read_text())
    p4v = json.loads((OUT_DIR / "paper4_verified_data.json").read_text())

    # Fetch J235116 0900280101 light curve for panel (e)
    curves_2351 = retrieve_srctsr("0900280101", 2)
    origin = min(float(np.nanmin(c["TIME"])) for c in curves_2351.values())
    rb_pn = rebin_qpo(curves_2351["PN"], origin, dt=1000.0, min_fracexp=0.50)
    rb_m2 = rebin_qpo(curves_2351["M2"], origin, dt=1000.0, min_fracexp=0.50)

    # 3. Render 300-dpi 6-panel publication figure (2 cols x 3 rows)
    plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in"})
    fig = plt.figure(figsize=(11.5, 9.2), dpi=300)
    gs = fig.add_gridspec(3, 2, wspace=0.25, hspace=0.30, left=0.075, right=0.975, top=0.935, bottom=0.065)

    # --- LEFT COLUMN: 5XMM J103947.8-084807 ---
    # (a) X-ray light curve + steady sibling
    ax_a = fig.add_subplot(gs[0, 0])
    eps1039 = dh5["j103947_xmm_epochs"]
    xy = [r["year"] for r in eps1039]
    xf = [float(r["ep_flux"]) * 1e12 for r in eps1039]
    xe = [float(r["ep_flux_err"]) * 1e12 for r in eps1039]
    sib0 = p4v["j103947_siblings"][0]
    sf = [sib0["fluxes"][o] * 1e12 for o in ("0677181501", "0720251801", "0881071701")]
    ax_a.errorbar(xy, xf, yerr=xe, fmt="o-", ms=6.5, lw=1.3, color="#1f4e79", capsize=2.5, label="5XMM J103947.8-084807 (0.2–12 keV)")
    ax_a.errorbar([2020.35], [0.347], yerr=[0.065], fmt="D", ms=6.5, color="#e67e22", capsize=2.5, label="eRASS1 (0.2–2.3 keV)")
    ax_a.plot(xy, sf, "s--", ms=4.5, lw=1.0, color="#7f8c8d", alpha=0.85, label="Same-FOV sibling (1.12×)")
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.02, 7.5)
    ax_a.set_xlim(2009.8, 2026.0)
    ax_a.set_ylabel("X-ray Flux ($10^{-12}$ cgs)")
    ax_a.set_title("(a) 5XMM J103947.8-084807 ($z=0.0626$): X-Ray Shut-Off", fontsize=9.2, fontweight="bold")
    ax_a.annotate("51.8× shut-off\n(26.6σ)", xy=(2021.43, 0.049), xytext=(2014.5, 0.042),
                  arrowprops=dict(arrowstyle="->", color="#1f4e79", lw=1.1), fontsize=8, fontweight="bold", color="#1f4e79")
    ax_a.grid(alpha=0.22, which="both")
    ax_a.legend(loc="upper right", fontsize=6.8, frameon=True)

    # (b) WISE / NEOWISE-R 14-year MIR light curve
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
    neo = ver["5XMM J103947.8-084807"]["allwise_2010"] + prec["5XMM J103947.8-084807"]["neowise"]
    neo.sort(key=lambda x: x["year"])
    ny = [v["year"] for v in neo]
    ax_b.errorbar(ny, [v["w1"] for v in neo], yerr=[v["w1_err"] for v in neo], fmt="o-", ms=4.2, lw=1.2, color="#27ae60", label="WISE W1 (3.4 μm)")
    ax_b.errorbar(ny, [v["w2"] for v in neo], yerr=[v["w2_err"] for v in neo], fmt="s-", ms=4.2, lw=1.2, color="#c0392b", label="WISE W2 (4.6 μm)")
    ax_b.axhline(13.765, color="#27ae60", ls=":", lw=0.8, alpha=0.7)
    ax_b.axhline(13.588, color="#c0392b", ls=":", lw=0.8, alpha=0.7)
    ax_b.invert_yaxis()
    ax_b.set_ylim(13.95, 12.46)
    ax_b.set_ylabel("WISE Mag (Vega)")
    ax_b.set_title("(b) AllWISE + NEOWISE-R: 3 Repeating Flares & Torus Collapse", fontsize=9.2, fontweight="bold")
    for yr_pk, y_txt, lbl in [(2014.94, 12.71, "F1"), (2016.93, 12.63, "F2 (+2.0 yr)"), (2019.55, 12.71, "F3 (+2.4 yr)")]:
        ax_b.text(yr_pk, y_txt, lbl, ha="center", fontsize=7.0, color="#922b21", fontweight="bold")
    ax_b.text(2023.2, 13.06, "ΔW2 = +0.76 mag\n(>25σ collapse)", ha="center", fontsize=7.0, color="#922b21",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#c0392b", alpha=0.88))
    ax_b.grid(alpha=0.22)
    ax_b.legend(loc="lower left", fontsize=6.9)

    # (c) ZTF optical collapse + inset Legacy DR10 elliptical host
    ax_c = fig.add_subplot(gs[2, 0], sharex=ax_a)
    ztf = prec["5XMM J103947.8-084807"]["ztf_yearly"]
    for flt, col, mk in (("zg", "#1f77b4", "o-"), ("zr", "#d62728", "s-"), ("zi", "#795548", "^-")):
        if flt in ztf:
            yz = sorted(int(k) for k in ztf[flt])
            meds = [ztf[flt][str(y)]["med"] for y in yz]
            errs = [ztf[flt][str(y)]["std"] / math.sqrt(max(ztf[flt][str(y)]["n"], 1)) for y in yz]
            ax_c.errorbar([y + 0.5 for y in yz], meds, yerr=errs, fmt=mk, ms=4.5, lw=1.2, color=col, label=f"ZTF {flt}")
    ax_c.invert_yaxis()
    ax_c.set_ylim(18.68, 17.05)
    ax_c.set_ylabel("ZTF Mag (AB)")
    ax_c.set_xlabel("Year (UTC)")
    ax_c.set_title("(c) ZTF DR22 Blue Disk Collapse + Legacy DR10 Host (30″)", fontsize=9.2, fontweight="bold")
    ax_c.grid(alpha=0.22)
    ax_c.legend(loc="lower right", fontsize=6.9, ncol=3)
    for ax in (ax_a, ax_b, ax_c):
        ax.axvline(2013.39, color="#1f4e79", ls="--", lw=0.7, alpha=0.45)
        ax.axvline(2020.35, color="#e67e22", ls="--", lw=0.7, alpha=0.55)
        ax.axvline(2021.43, color="#8e44ad", ls="--", lw=0.7, alpha=0.55)

    # Inset optical cutout of J103947 host on left side of panel (c)
    ins_c = ax_c.inset_axes([0.025, 0.08, 0.33, 0.84])
    img_1039 = Image.open(DH5_DIR / "cutouts/J103947_8m084807_lsdr10_30as.jpg")
    ins_c.imshow(img_1039)
    ins_c.add_patch(Circle((100, 100), 10, fill=False, ec="#00ff88", lw=1.2))
    ins_c.text(6, 16, "2MASX host (z=0.0626)", fontsize=6.0, color="white", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.18", fc="black", ec="none", alpha=0.65))
    ins_c.set_xticks([])
    ins_c.set_yticks([])

    # --- RIGHT COLUMN: 5XMM J235116.4-260109 ---
    # (d) 3-epoch 1,932x outburst & >128x decay + flat 2.1' sibling
    ax_d = fig.add_subplot(gs[0, 1])
    eps2351 = dh5["j235116_xmm_epochs"]
    # Plot epochs as discrete categorical/year positions with clean break
    x_pos = [0, 1, 2]
    x_lbl = ["2003-06-21\n(0148990101)", "2022-06-01\n(0900280101)", "2022-12-24\n(0900280201)"]
    # Use 2-sigma upper limit where flux < 2*err (2003 & 2022-12)
    f_2351 = [float(r["ep_flux"]) * 1e13 for r in eps2351]
    e_2351 = [float(r["ep_flux_err"]) * 1e13 for r in eps2351]
    ul_2003 = (float(eps2351[0]["ep_flux"]) + 2.0 * float(eps2351[0]["ep_flux_err"])) * 1e13
    ul_2022b = (float(eps2351[2]["ep_flux"]) + 2.0 * float(eps2351[2]["ep_flux_err"])) * 1e13
    ax_d.errorbar([1], [f_2351[1]], yerr=[e_2351[1]], fmt="o", ms=8, color="#8e44ad", capsize=3, label="5XMM J235116.4-260109 (Peak)")
    ax_d.errorbar([0, 2], [ul_2003, ul_2022b], yerr=[0.35 * ul_2003, 0.35 * ul_2022b], uplims=True, fmt="v", ms=6.5, color="#8e44ad", label="Off-state (2σ upper limit)")
    ax_d.plot([0, 1, 2], [ul_2003, f_2351[1], ul_2022b], "-", lw=1.0, color="#8e44ad", alpha=0.5)
    # 2.1' neighbor sibling 5XMM J235116.1-260316 (1.09x!)
    sib23 = [s for s in p4v["j235116_siblings"] if s["iauname"] == "5XMM J235116.1-260316"][0]
    sf23 = [sib23["fluxes"][o] * 1e13 for o in ("0148990101", "0900280101", "0900280201")]
    ax_d.plot(x_pos, sf23, "s--", ms=5.5, lw=1.1, color="#7f8c8d", label="2.1′ sibling J235116.1 (1.09×)")
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.015, 6.0)
    ax_d.set_xlim(-0.35, 2.35)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(x_lbl, fontsize=7.5)
    ax_d.set_ylabel("X-ray Flux ($10^{-13}$ cgs)")
    ax_d.set_title("(d) 5XMM J235116.4-260109: 1,932× Outburst & >128× Decay", fontsize=9.2, fontweight="bold")
    ax_d.annotate("9,481 PN + 2,203 M2 cts\n(52.3σ jump)", xy=(1.0, 2.00), xytext=(0.05, 2.4),
                  arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.0), fontsize=7.5, fontweight="bold", color="#6c3483")
    ax_d.grid(alpha=0.22, which="both")
    ax_d.legend(loc="lower left", fontsize=6.7)

    # (e) Peak 0900280101 123 ks PN + MOS2 light curve
    ax_e = fig.add_subplot(gs[1, 1])
    t_pn = (rb_pn["t"] - origin) / 1000.0
    r_pn = rb_pn["cts"] / rb_pn["exp"]
    e_pn = np.sqrt(np.maximum(rb_pn["var_cts"], 1e-12)) / rb_pn["exp"]
    t_m2 = (rb_m2["t"] - origin) / 1000.0
    r_m2 = rb_m2["cts"] / rb_m2["exp"]
    e_m2 = np.sqrt(np.maximum(rb_m2["var_cts"], 1e-12)) / rb_m2["exp"]
    ax_e.errorbar(t_pn, r_pn, yerr=e_pn, fmt="o-", ms=2.6, lw=0.8, color="#1f4e79", label="EPIC-PN (1 ks bins, $F_{\\rm var}=0.21$)")
    ax_e.errorbar(t_m2, r_m2 * 5.0, yerr=e_m2 * 5.0, fmt="s-", ms=2.2, lw=0.7, color="#27ae60", alpha=0.8, label="EPIC-MOS2 × 5 ($F_{\\rm var}=0.20$)")
    ax_e.set_ylabel("Count Rate (cts s$^{-1}$)")
    ax_e.set_xlabel("Elapsed Time in 0900280101 (ks)")
    ax_e.set_title("(e) Peak 123 ks Light Curve: Sustained Aperiodic Accretion", fontsize=9.2, fontweight="bold")
    ax_e.set_ylim(0, 0.24)
    ax_e.grid(alpha=0.22)
    ax_e.legend(loc="upper right", fontsize=7.0)

    # (f) EPIC-PN SRSPEC comparison (Supersoft J235116 vs Hard AGN J103947) + Legacy DR10 dark cutout
    ax_f = fig.add_subplot(gs[2, 1])
    if sp_2351.get("status") == "OK":
        e_x = np.array(sp_2351["e_mid"])
        y23 = np.array(sp_2351["rate_per_keV"])
        err23 = np.array(sp_2351["err_per_keV"])
        m23 = y23 > 0
        ax_f.errorbar(e_x[m23], y23[m23] / np.max(y23[m23]), yerr=err23[m23] / np.max(y23[m23]),
                      fmt="o-", ms=4.5, lw=1.3, color="#8e44ad",
                      label=f"J235116 Peak ($E_{{\\rm med}}={sp_2351['E_med_keV']}$ keV, {int(100*sp_2351['frac_0p2_1'])}% <1 keV)")
    if sp_1039_13.get("status") == "OK":
        e_x2 = np.array(sp_1039_13["e_mid"])
        y10 = np.array(sp_1039_13["rate_per_keV"])
        err10 = np.array(sp_1039_13["err_per_keV"])
        m10 = y10 > 0
        ax_f.errorbar(e_x2[m10], y10[m10] / np.max(y10[m10]), yerr=err10[m10] / np.max(y10[m10]),
                      fmt="s--", ms=4.0, lw=1.1, color="#1f4e79", alpha=0.85,
                      label=f"J103947 Peak ($E_{{\\rm med}}={sp_1039_13['E_med_keV']}$ keV, broadband AGN)")
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_xlim(0.18, 9.0)
    ax_f.set_ylim(2e-4, 2.2)
    ax_f.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0, 8.0])
    ax_f.set_xticklabels(["0.2", "0.5", "1", "2", "5", "8"])
    ax_f.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_f.set_xlabel("Photon Energy (keV)")
    ax_f.set_ylabel("Norm. EPIC-PN Count Rate")
    ax_f.set_title("(f) EPIC-PN Spectra + J235116 Legacy DR10 Cutout (30″)", fontsize=9.2, fontweight="bold")
    ax_f.grid(alpha=0.22, which="both")
    ax_f.legend(loc="lower left", fontsize=6.5)

    # Inset dark-sky optical cutout of J235116 cleanly in upper-right of panel (f)
    ins_f = ax_f.inset_axes([0.65, 0.42, 0.33, 0.54])
    img_2351 = Image.open(DH5_DIR / "cutouts/J235116_4m260109_lsdr10_30as.jpg")
    ins_f.imshow(img_2351)
    ins_f.add_patch(Circle((100, 100), 10, fill=False, ec="#00ff88", lw=1.2))
    ins_f.text(6, 186, "g>25.5 (4.3″ to gal)", fontsize=5.8, color="white", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.16", fc="black", ec="none", alpha=0.65))
    ins_f.set_xticks([])
    ins_f.set_yticks([])

    fig.suptitle("Two Unreported Extreme Extragalactic Transients from a Blind 5XMM-DR15 Inter-Epoch Search", fontsize=11.2, fontweight="bold", y=0.98)
    fig_p = OUT_DIR / "fig1_dh5_transients.png"
    fig.savefig(fig_p, dpi=300)
    plt.close(fig)
    print(f"Saved 300-dpi figure -> {fig_p}", flush=True)


if __name__ == "__main__":
    main()
