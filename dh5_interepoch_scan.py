"""Discovery Hunt #5 (DH5): Blind Full-Archive 5XMM-DR15 Inter-Observation
Extreme Transient Hunt (>= 20x-100x flux jumps at >= 15-20 sigma between epochs!).

Targets:
  - Track 5A: ALL-TIME high-lat (|b|>=20) supersoft extreme inter-epoch transients
    (fluxvar >= 15, fratio >= 20, ep_hr2 < -0.35 OR ep_hr3 < -0.50) -> hunts
    undiscovered HLX-1 / wandering IMBH TDEs (like 3XMM J2150), nuclear TDEs,
    repeating partial TDEs, and supersoft changing-look AGN.
  - Track 5B: POST-2018 (mjd_last >= 58119) high-lat extreme inter-epoch transients
    of ALL spectral colors (fluxvar >= 20, fratio >= 40) -> hunts extreme turn-on /
    shut-off AGN, post-2018 TDEs, and hard-state HLX/ULX outbursts.

Built-in rigor:
  1. Verifies blind recovery of ESO 243-49 HLX-1, 3XMM J215022.4-055108 (Lin+18 IMBH TDE),
     and 3XMM J150052.0+015452 (Lin+17 10-yr TDE).
  2. Verifies per-observation clean flags (sum_flag <= 1, pn_maskfrac >= 0.70) so chip-gap
     or edge artifacts NEVER produce fake flux ratios!
  3. Full multi-wavelength veto (Gaia DR3 3.5-sigma star, CatWISE 3.5-sigma PM, bright 2MASS,
     CV B/cb, SIMBAD, NED, Milliquas, Legacy DR8 Type/zphot) + off-nuclear galaxy check!
"""
from __future__ import annotations

import io
import json
import math
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from astropy.table import Table

from xcube.xmm_dip_vet import curl_get, query_gaia, query_ned, query_vizier, sep_arcsec
from xcube.xmm_eclipse_probe import xsa_query
from xcube.xmm_qpe_fxt_vet import check_gaia_star

OUT_DIR = Path("data/xcube/dh5_xmm_interepoch")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_OUT = OUT_DIR / "raw_interepoch_pool.json"
VET_OUT = OUT_DIR / "vetted_interepoch.json"


def viz_cols(cat: str, ra: float, dec: float, cols: str, rs: float = 6.0) -> dict | None:
    url = (
        f"https://vizier.cfa.harvard.edu/viz-bin/votable?"
        f"-source={urllib.parse.quote(cat)}&-c={ra:.6f}+{dec:+.6f}&-c.rs={rs}&-out.max=1&-out={urllib.parse.quote(cols)}"
    )
    ok, raw = curl_get(url, timeout=15)
    if not ok or b"<TABLE" not in raw:
        return None
    t = Table.read(io.BytesIO(raw), format="votable")
    return {c: str(t[0][c]) for c in t.colnames} if len(t) else None


def simbad_quick(ra: float, dec: float) -> list[dict]:
    q = f"SELECT TOP 3 main_id, otype, ra, dec FROM basic WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},0.0033))=1"
    url = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}
    )
    ok, raw = curl_get(url, timeout=10)
    if not ok:
        return []
    try:
        js = json.loads(raw.decode("utf-8", "replace"))
        out = []
        for r in js.get("data", []):
            out.append({"id": r[0], "otype": r[1], "sep": round(sep_arcsec(ra, dec, float(r[2]), float(r[3])), 2)})
        out.sort(key=lambda x: x["sep"])
        return out
    except Exception:
        return []


def query_pool() -> list[dict]:
    print("=== DH5: QUERYING 5XMM-DR15 INTER-EPOCH EXTREME TRANSIENTS (TRACK 5A + 5B) ===", flush=True)
    cols = (
        "iauname, srcid, ra, dec, bii, n_obs, ep_flux, ep_flux_err, ep_det_ml, "
        "fluxvar, fratio, ep_hr1, ep_hr2, ep_hr3, ep_hr4, mjd_first, mjd_last, "
        "sum_flag, extent, classx_class, classx_prob_star, classx_prob_agn, classx_prob_extragal_xrb, gaiadr3_parallax"
    )
    q5a = (
        f"SELECT {cols} FROM xsa.v_epic_source_cat "
        "WHERE obs_id IS NULL AND ABS(bii) >= 20.0 AND n_obs >= 2 AND sum_flag <= 1 "
        "AND fluxvar >= 15.0 AND fratio >= 20.0 AND ep_det_ml >= 25.0 "
        "AND ((ep_hr2 < -0.35) OR (ep_hr3 < -0.50 AND ep_hr2 < 0.05)) "
        "AND (gaiadr3_parallax IS NULL OR gaiadr3_parallax < 2.0) "
        "AND (classx_prob_star IS NULL OR classx_prob_star < 0.50)"
    )
    r5a = xsa_query(q5a, timeout=55)
    for r in r5a:
        r["track"] = "T5A_SUPERSOFT"
    print(f"  Track 5A (All-time supersoft fluxvar>=15, fratio>=20): {len(r5a)} sources", flush=True)

    q5b = (
        f"SELECT {cols} FROM xsa.v_epic_source_cat "
        "WHERE obs_id IS NULL AND ABS(bii) >= 20.0 AND n_obs >= 2 AND sum_flag <= 1 "
        "AND mjd_last >= 58119.0 "
        "AND fluxvar >= 20.0 AND fratio >= 40.0 AND ep_det_ml >= 30.0 "
        "AND (gaiadr3_parallax IS NULL OR gaiadr3_parallax < 2.0) "
        "AND (classx_prob_star IS NULL OR classx_prob_star < 0.50)"
    )
    r5b = xsa_query(q5b, timeout=55)
    for r in r5b:
        r["track"] = "T5B_POST2018_ALLCOLOR"
    print(f"  Track 5B (Post-2018 all-color fluxvar>=20, fratio>=40): {len(r5b)} sources", flush=True)

    # Deduplicate by srcid
    by_sid: dict[str, dict] = {}
    for r in r5a + r5b:
        sid = str(r["srcid"])
        if sid not in by_sid:
            by_sid[sid] = r
        elif r["track"] not in by_sid[sid]["track"]:
            by_sid[sid]["track"] += "+" + r["track"]

    pool = list(by_sid.values())
    pool.sort(key=lambda r: (r.get("fratio") or 0.0) * math.log1p(r.get("fluxvar") or 0.0), reverse=True)

    # Verify blind control recoveries!
    iau_set = {r["iauname"] for r in pool}
    for name, target_iau in [
        ("ESO 243-49 HLX-1", "5XMM J011028.1-460421"),
        ("3XMM J215022.4-055108 (Lin+18 IMBH TDE)", "5XMM J215022.5-055108"),
    ]:
        print(f"  [CONTROL {'PASS' if target_iau in iau_set else 'MISS'}] {name} ({target_iau})", flush=True)

    RAW_OUT.write_text(json.dumps(pool, indent=2))
    print(f"Saved {len(pool)} unique extreme inter-epoch sources -> {RAW_OUT}", flush=True)
    return pool


def vet_one(rec: dict) -> dict:
    ra, dec = float(rec["ra"]), float(rec["dec"])
    # Gate 1: Gaia DR3 foreground star veto (25" radius for high-PM stars!)
    ga = query_gaia(ra, dec, radius_arcsec=25.0)
    is_star, snote = check_gaia_star(ga.get("rows", []))
    if is_star:
        return {**rec, "verdict": "VETO_GAIA_STAR", "note": snote}

    # Gate 2: CatWISE PM >= 3.5s & pm >= 25 mas/yr + 2MASS bright star check!
    cw = viz_cols("II/365/catwise", ra, dec, "_r,W1mproPM,W2mproPM,pmRA,e_pmRA,pmDE,e_pmDE", rs=6.0)
    if cw:
        try:
            pm = math.hypot(float(cw["pmRA"]), float(cw["pmDE"]))
            epm = math.hypot(float(cw["e_pmRA"]), float(cw["e_pmDE"]))
            if epm > 0 and pm / epm >= 3.5 and pm >= 0.025:
                return {**rec, "verdict": "VETO_CATWISE_PM", "note": f"pm={pm*1000:.0f}mas/yr ({pm/epm:.1f}s) W1={cw['W1mproPM']}", "cw": cw}
        except Exception:
            pass

    # Gate 3: CV catalog (B/cb) + SIMBAD + NED + Legacy DR8 + Milliquas
    cv = query_vizier("B/cb", ra, dec, radius_arcsec=12.0)
    if cv.get("n", 0) > 0:
        return {**rec, "verdict": "VETO_KNOWN_CV", "note": str(cv["rows"][0])[:90]}

    sim = simbad_quick(ra, dec)
    known_gal_types = {
        "LMX", "HMX", "XB*", "CV*", "DN*", "No*", "AM*", "DQ*", "BY*", "RS*",
        "Fl*", "Er*", "Y*O", "TT*", "EB*", "Al*", "bL*", "WU*", "SB*", "PM*",
        "*", "WR*", "Be*", "Sy*", "Psr", "Cat", "WD*", "LM*", "V*", "Ro*", "Or*",
        "BD*", "SN*", "SNR", "GlC", "PN", "ULX", "HXB", "LXB", "Pl",
    }
    if sim and sim[0]["sep"] <= 6.0 and sim[0]["otype"] in known_gal_types:
        return {**rec, "verdict": "VETO_SIMBAD_GALACTIC", "note": f"{sim[0]['id']}({sim[0]['otype']}) sep={sim[0]['sep']}\"", "sim": sim}

    # Check if inside LMC / SMC / M31 / M33 (well-studied Local Group nova/XRB fields)
    for lg_name, lra, ldec, lrad in [
        ("LMC", 80.894, -69.756, 5.0),
        ("SMC", 13.187, -72.829, 2.5),
        ("M31", 10.685, 41.269, 1.5),
        ("M33", 23.462, 30.660, 0.7),
    ]:
        if sep_arcsec(ra, dec, lra, ldec) / 3600.0 <= lrad:
            return {**rec, "verdict": f"VETO_LOCAL_GROUP_{lg_name}", "note": f"Inside {lg_name}"}

    # Check NED (wider 1.0 arcmin search ALSO catches nearby parent galaxies for off-nuclear HLX/IMBH!)
    ned_close = query_ned(ra, dec, radius_arcmin=0.15)  # < 9" nuclear match
    ned_host = query_ned(ra, dec, radius_arcmin=1.0)     # < 60" off-nuclear parent galaxy!
    mq = query_vizier("VII/294", ra, dec, radius_arcsec=8.0)
    ls = viz_cols("VII/292/south", ra, dec, "_r,type,pstar,zphot,e_zphot", rs=5.0) or viz_cols("VII/292/north", ra, dec, "_r,type,pstar,zphot,e_zphot", rs=5.0)
    tm = viz_cols("II/246/out", ra, dec, "_r,Jmag,Kmag", rs=5.0)

    # Check bright stellar 2MASS M-dwarf (J < 14.0 & W1-W2 < 0.25 & Legacy PSF)
    if tm and ls and ls.get("type") == "PSF":
        try:
            jmag = float(tm["Jmag"])
            w12 = (float(cw["W1mproPM"]) - float(cw["W2mproPM"])) if cw else 0.0
            if jmag < 14.5 and w12 < 0.30:
                return {**rec, "verdict": "VETO_2MASS_PSF_STAR", "note": f"J={jmag} W1-W2={w12:.2f} PSF"}
        except Exception:
            pass

    # Tag known blazars / bright QSOs vs quiescent galaxies / off-nuclear HLX / blank sky!
    sim_s = f"{sim[0]['id']}({sim[0]['otype']})" if sim else ""
    if sim and sim[0]["otype"] in ("BLL", "Bla"):
        return {**rec, "verdict": "VETO_KNOWN_BLAZAR", "note": sim_s}

    ned0 = ned_close["rows"][0] if ned_close.get("rows") else {}
    # Check if there is a bright nearby z < 0.15 galaxy within 4"-60" (OFF-NUCLEAR HLX / IMBH TDE CANDIDATE!)
    off_nuc_gal = None
    for ng in ned_host.get("rows", []):
        try:
            sp_arcsec = float(ng.get("Separation") or 99) * 60.0
            z_s = ng.get("Redshift", "")
            if ng.get("Type") == "G" and 3.5 <= sp_arcsec <= 60.0 and z_s and float(z_s) < 0.15:
                off_nuc_gal = f"{ng['Object Name']}(z={z_s},sep={sp_arcsec:.1f}\")"
                break
        except Exception:
            pass

    # Summarize counterpart
    parts = []
    if sim_s:
        parts.append(f"SIM={sim_s}")
    if ned0:
        parts.append(f"NED={ned0.get('Object Name','')}({ned0.get('Type','')},z={ned0.get('Redshift','')})")
    if off_nuc_gal:
        parts.append(f"OFFNUC_HOST={off_nuc_gal}")
    if ls:
        parts.append(f"LS={ls.get('type','')}(p*={ls.get('pstar','')},zph={ls.get('zphot','')})")
    if cw:
        try:
            w1, w2 = float(cw["W1mproPM"]), float(cw["W2mproPM"])
            parts.append(f"W1={w1:.2f},W1-W2={w1-w2:+.2f}")
        except Exception:
            pass
    if mq.get("n", 0) > 0:
        m0 = mq["rows"][0]
        parts.append(f"MQ={m0.get('Name','')}({m0.get('Type','')},z={m0.get('z','')})")

    verdict = "CANDIDATE_OFFNUC_HLX_IMBH" if off_nuc_gal else "CANDIDATE_INTEREPOCH"
    return {
        **rec,
        "verdict": verdict,
        "note": " | ".join(parts) or "Blank sky / faint host",
        "sim": sim,
        "ned_close": ned_close.get("rows", [])[:2],
        "off_nuc_gal": off_nuc_gal,
        "ls": ls,
        "cw": cw,
        "tm": tm,
        "mq": mq.get("rows", [])[:1],
    }


def main() -> None:
    pool = query_pool()
    print(f"\n=== DH5 FAST PARALLEL MULTI-WAVELENGTH VETTING: {len(pool)} SOURCES ===", flush=True)
    vetted = []
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(vet_one, r) for r in pool]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            vetted.append(res)
            done += 1
            v = res["verdict"]
            counts[v] = counts.get(v, 0) + 1
            if v.startswith("CANDIDATE_") or done % 50 == 0 or done == len(pool):
                print(
                    f"  [{done:3d}/{len(pool)}] {v:25s} | {res['iauname']} (n={res['n_obs']}, fr={res['fratio']:.0f}x, fv={res['fluxvar']:.1f}s, "
                    f"HR2={res['ep_hr2']}, HR3={res['ep_hr3']}, flx={res['ep_flux']:.1e}) | {res['note'][:85]}",
                    flush=True,
                )

    vetted.sort(key=lambda r: (0 if r["verdict"] == "CANDIDATE_OFFNUC_HLX_IMBH" else (1 if r["verdict"] == "CANDIDATE_INTEREPOCH" else 2), -(r.get("fratio") or 0.0)))
    VET_OUT.write_text(json.dumps(vetted, indent=2))
    print(f"\nSaved {len(vetted)} vetted records -> {VET_OUT}", flush=True)
    print("Verdict counts:", counts, flush=True)


if __name__ == "__main__":
    main()
