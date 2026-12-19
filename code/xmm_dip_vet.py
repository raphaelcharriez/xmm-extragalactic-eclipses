"""Lead 1 Stage 4: 7-Gate Adversarial Vetting & 4-Panel Diagnostic Dossiers for XMM 3-Camera Dip Hits."""
from __future__ import annotations

import io
import json
import math
import subprocess
import urllib.parse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from PIL import Image

from xcube.xmm_dip_scan import OUT_DIR, SCAN_CKPT, rebin_camera, retrieve_srctsr

VET_OUT = OUT_DIR / "vetted_hits.json"
DOSSIER_DIR = OUT_DIR / "dossiers"
DOSSIER_DIR.mkdir(parents=True, exist_ok=True)


def curl_get(url: str, timeout: int = 25) -> tuple[bool, bytes]:
    p = subprocess.run(["curl", "-fsSLk", "--max-time", str(timeout), url], capture_output=True)
    return (p.returncode == 0 and len(p.stdout) > 0), p.stdout


def sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    ddec = (dec2 - dec1) * 3600.0
    dra = (ra2 - ra1) * math.cos(math.radians(0.5 * (dec1 + dec2))) * 3600.0
    return math.hypot(dra, ddec)


def query_simbad(ra: float, dec: float, radius_arcsec: float = 15.0) -> dict:
    r_deg = radius_arcsec / 3600.0
    q = (
        "SELECT TOP 8 main_id, otype, ra, dec FROM basic "
        f"WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},{r_deg:.6f}))=1"
    )
    url = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}
    )
    ok, raw = curl_get(url, timeout=15)
    if not ok:
        return {"status": "ERROR", "rows": []}
    try:
        js = json.loads(raw.decode("utf-8", "replace"))
        cols = [m["name"] for m in js.get("metadata", [])]
        rows = [dict(zip(cols, r)) for r in js.get("data", [])]
        for r in rows:
            r["sep_arcsec"] = round(sep_arcsec(ra, dec, float(r["ra"]), float(r["dec"])), 2)
        rows.sort(key=lambda r: r["sep_arcsec"])
        return {"status": "OK", "n": len(rows), "rows": rows[:5]}
    except Exception as e:
        return {"status": "ERROR", "error": str(e), "rows": []}


def query_gaia(ra: float, dec: float, radius_arcsec: float = 10.0) -> dict:
    r_deg = radius_arcsec / 3600.0
    q = (
        "SELECT TOP 5 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, parallax_error, "
        "pmra, pmra_error, pmdec, pmdec_error "
        "FROM gaiadr3.gaia_source "
        f"WHERE CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',{ra:.6f},{dec:.6f},{r_deg:.6f}))=1"
    )
    url = "https://gea.esac.esa.int/tap-server/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}
    )
    ok, raw = curl_get(url, timeout=20)
    if not ok:
        return {"status": "ERROR", "rows": []}
    try:
        js = json.loads(raw.decode("utf-8", "replace"))
        cols = [m["name"] for m in js.get("metadata", [])]
        rows = [dict(zip(cols, r)) for r in js.get("data", [])]
        for r in rows:
            r["sep_arcsec"] = round(sep_arcsec(ra, dec, float(r["ra"]), float(r["dec"])), 2)
        rows.sort(key=lambda r: r["sep_arcsec"])
        return {"status": "OK", "n": len(rows), "rows": rows}
    except Exception as e:
        return {"status": "ERROR", "error": str(e), "rows": []}


def query_vizier(cat: str, ra: float, dec: float, radius_arcsec: float = 15.0) -> dict:
    url = (
        f"https://vizier.cfa.harvard.edu/viz-bin/votable?"
        f"-source={urllib.parse.quote(cat)}&-c={ra:.6f}+{dec:+.6f}&-c.rs={radius_arcsec}&-out.max=5&-out.all=1"
    )
    ok, raw = curl_get(url, timeout=25)
    if not ok:
        return {"status": "ERROR", "rows": []}
    try:
        if b"<TABLE" not in raw:
            return {"status": "OK", "n": 0, "rows": []}
        t = Table.read(io.BytesIO(raw), format="votable")
        rows = [{c: str(r[c]) for c in t.colnames[:15]} for r in t[:5]]
        return {"status": "OK", "n": len(t), "rows": rows}
    except Exception as e:
        return {"status": "ERROR", "error": str(e), "rows": []}


def query_ned(ra: float, dec: float, radius_arcmin: float = 0.25) -> dict:
    url = (
        "https://ned.ipac.caltech.edu/cgi-bin/objsearch?"
        f"search_type=Near+Position+Search&in_csys=Equatorial&in_equinox=J2000.0"
        f"&lon={ra:.6f}d&lat={dec:.6f}d&radius={radius_arcmin:.3f}&of=ascii_bar"
    )
    ok, raw = curl_get(url, timeout=20)
    if not ok:
        return {"status": "ERROR", "rows": []}
    lines = [l for l in raw.decode("utf-8", "replace").splitlines() if "|" in l and not l.startswith("#")]
    if len(lines) < 2:
        return {"status": "OK", "n": 0, "rows": []}
    hdr = [h.strip() for h in lines[0].split("|")]
    rows = []
    for l in lines[1:6]:
        vals = [v.strip() for v in l.split("|")]
        if len(vals) == len(hdr):
            d = dict(zip(hdr, vals))
            rows.append({k: d.get(k, "") for k in ("Object Name", "Type", "Redshift", "Separation", "References")})
    return {"status": "OK", "n": len(rows), "rows": rows}


def classify_candidate(rec: dict, vet: dict) -> tuple[str, str]:
    """Ruthless adversarial classification into KNOWN_* vs TIER1_CANDIDATE / TIER2_REVIEW."""
    sim_rows = vet.get("simbad", {}).get("rows", [])
    gaia_rows = vet.get("gaia", {}).get("rows", [])
    cv_n = vet.get("vizier_cv", {}).get("n", 0)
    mq_n = vet.get("vizier_mq", {}).get("n", 0)
    hec_rows = vet.get("vizier_hecate", {}).get("rows", [])

    # Check SIMBAD known eclipsing/Galactic/AGN classes
    known_gal_types = {"LMX", "HMX", "XB*", "CV*", "DN*", "No*", "AM*", "DQ*", "BY*", "RS*", "Fl*", "Er*", "Y*O", "TT*", "EB*", "Al*", "bL*", "WU*", "SB*", "PM*", "*", "WR*", "Be*", "Sy*", "Psr", "Cat"}
    known_agn_types = {"Sy1", "Sy2", "SyG", "QSO", "AGN", "BLL", "Bla", "LIN", "rG", "EmG"}

    sim_id = sim_rows[0]["main_id"] if sim_rows else ""
    sim_ot = sim_rows[0]["otype"] if sim_rows else ""
    sim_sep = float(sim_rows[0]["sep_arcsec"]) if sim_rows else 999.0

    # Check Gaia foreground star (< 5" and >= 3-sigma positive parallax or >= 3-sigma proper motion!)
    gaia_star = False
    gaia_note = ""
    for g in gaia_rows:
        sep = float(g.get("sep_arcsec") or 99)
        plx = g.get("parallax")
        eplx = g.get("parallax_error")
        pmra = g.get("pmra")
        epmra = g.get("pmra_error")
        pmdec = g.get("pmdec")
        epmdec = g.get("pmdec_error")
        gmag = g.get("phot_g_mean_mag")
        if sep <= 5.0:
            plx_snr = (float(plx) / float(eplx)) if (plx is not None and eplx and float(eplx) > 0) else 0.0
            pm = math.hypot(float(pmra or 0), float(pmdec or 0))
            epm = math.hypot(float(epmra or 99), float(epmdec or 99))
            pm_snr = pm / epm if epm > 0 else 0.0
            if plx_snr >= 3.5 or (pm >= 5.0 and pm_snr >= 3.5):
                gaia_star = True
                gaia_note = f"Gaia G={gmag:.2f} sep={sep:.1f}\" plx/e={plx_snr:.1f} pm={pm:.1f}({pm_snr:.1f}σ)"
                break

    if cv_n > 0:
        return "REJECT_KNOWN_CV", f"Ritter&Kolb CV catalog match ({sim_id} {sim_ot})"
    if sim_rows and sim_sep <= 8.0 and (sim_ot in known_gal_types or any(k in sim_ot for k in ("XB", "CV", "EB", "RS", "BY", "Fl", "Y*", "TT", "PM", "No", "DN", "AM", "DQ"))):
        return "REJECT_KNOWN_GAL_XRB_CV_STAR", f"SIMBAD {sim_id} ({sim_ot}) at {sim_sep:.1f}\""
    if gaia_star:
        return "REJECT_GAIA_FOREGROUND_STAR", f"{gaia_note} ({sim_id} {sim_ot})"

    ev = rec["events"][0]
    z_red = ev.get("Z_red") or 0.0
    dhr = ev.get("delta_HR")
    edhr = ev.get("err_delta_HR")
    achromatic = (
        dhr is not None
        and edhr is not None
        and (ev.get("depth_hard") or 0) >= 0.40
        and abs(dhr) <= max(0.20, 2.0 * edhr)
    )

    if (sim_rows and sim_sep <= 8.0 and sim_ot in known_agn_types) or mq_n > 0:
        # An achromatic sharp eclipse in a steady AGN or deep eclipsing AGN is still worth Tier 2 review!
        if z_red >= 4.0 and ev["depth_pn"] >= 0.65 and achromatic:
            return "TIER2_ACHROMATIC_AGN_DIP", f"Known AGN ({sim_id} {sim_ot}, MQ={mq_n}) with sharp achromatic dip (depth={ev['depth_pn']*100:.0f}%, Z_red={z_red:.1f})"
        return "REJECT_KNOWN_AGN_VARIABILITY", f"Known AGN/QSO ({sim_id} {sim_ot}, MQ={mq_n})"

    # Check API completeness (Gate 7: ERROR cannot enter Tier 1!)
    if vet.get("simbad", {}).get("status") != "OK" or vet.get("gaia", {}).get("status") != "OK":
        return "TIER2_VET_INCOMPLETE", "SIMBAD or Gaia API error"

    # High-value extragalactic / unidentified / ULX candidate!
    host_note = f"HECATE host={hec_rows[0].get('NED') or hec_rows[0].get('HyperLEDA')} D={hec_rows[0].get('D','?')}Mpc" if hec_rows else "field"
    if z_red >= 3.5 and ev["depth_pn"] >= 0.55 and ev["sigma_pn"] >= 6.0 and ev["sigma_mos"] >= 3.5:
        tag = "ACHROMATIC" if achromatic else "ABSORPTION/SOFT"
        return "TIER1_CANDIDATE", f"{tag} multi-cam dip | {host_note} | SIMBAD={sim_id or 'NONE'}({sim_ot}) | Z_red={z_red:.1f} dHR={dhr}"
    return "TIER2_INTERESTING", f"{host_note} | SIMBAD={sim_id or 'NONE'}({sim_ot}) | Z_red={z_red:.1f} depth={ev['depth_pn']*100:.0f}%"


def make_dossier_png(rec: dict, vet: dict, verdict: str, reason: str) -> str | None:
    obs = rec["obs_id"]
    src = int(rec["pps_srcnum"])
    ev = rec["events"][0]
    try:
        curves = retrieve_srctsr(obs, src)
    except Exception:
        return None

    origin = min(float(np.nanmin(d["TIME"])) for d in curves.values() if np.isfinite(d["TIME"]).any())
    dt = float(ev["grid"])
    t0 = float(ev["t_start"])
    w = float(ev["duration"])

    g_pn = rebin_camera(curves["PN"], origin, dt)
    g_m1 = rebin_camera(curves["M1"], origin, dt) if "M1" in curves else None
    g_m2 = rebin_camera(curves["M2"], origin, dt) if "M2" in curves else None
    if g_pn is None:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=140)
    iauname = rec.get("iauname") or f"obs{obs}_s{src}"
    fig.suptitle(
        f"{iauname}  |  ObsID {obs} (src {src})  |  {verdict}\n{reason}",
        fontsize=11, fontweight="bold",
    )

    def norm_curve(g):
        r = g["cts"] / g["exp"]
        e = np.sqrt(np.maximum(g["var_cts"], np.maximum(g["cts"], 0) + 1.84**2)) / g["exp"]
        med = float(np.median(r[r > 0])) if (r > 0).any() else 1.0
        return (g["t"] - origin) / 1000.0, r / med, e / med, med

    # Panel A: Full observation normalized 3-camera light curves
    ax = axes[0, 0]
    t0_ks, t1_ks = (t0 - origin) / 1000.0, (t0 + w - origin) / 1000.0
    ax.axvspan(t0_ks, t1_ks, color="crimson", alpha=0.18, label=f"Dip ({w:.0f}s)")
    for label, g, col, off in [("PN", g_pn, "#1f77b4", 0.0), ("M1", g_m1, "#ff7f0e", 0.0), ("M2", g_m2, "#2ca02c", 0.0)]:
        if g is not None:
            tk, rn, en, med = norm_curve(g)
            ax.errorbar(tk, rn + off, yerr=en, fmt="o-", ms=2.2, lw=0.8, alpha=0.75, color=col, label=f"{label} (med={med:.2f} ct/s)")
    ax.set_xlabel("Time since obs start (ks)")
    ax.set_ylabel("Normalized Rate (R / median)")
    ax.set_title("A. Full Observation 3-Camera Light Curve")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Zoomed dip window [t0 - 3W, t1 + 3W]
    ax = axes[0, 1]
    z_lo, z_hi = t0_ks - 3.0 * w / 1000.0, t1_ks + 3.0 * w / 1000.0
    ax.axvspan(t0_ks, t1_ks, color="crimson", alpha=0.18)
    for label, g, col in [("PN", g_pn, "#1f77b4"), ("M1", g_m1, "#ff7f0e"), ("M2", g_m2, "#2ca02c")]:
        if g is not None:
            tk, rn, en, _ = norm_curve(g)
            m = (tk >= z_lo) & (tk <= z_hi)
            if m.any():
                ax.errorbar(tk[m], rn[m], yerr=en[m], fmt="o-", ms=4, lw=1.2, alpha=0.85, color=col, label=label)
    ax.axhline(1.0, ls="--", color="gray", lw=0.8)
    ax.axhline(0.0, ls=":", color="black", lw=0.7)
    ax.set_xlim(z_lo, z_hi)
    ax.set_xlabel("Time since obs start (ks)")
    ax.set_ylabel("Normalized Rate")
    ax.set_title(
        f"B. Zoomed Dip | PN={ev['depth_pn']*100:.0f}% ({ev['sigma_pn']:.1f}σ), "
        f"{ev['best_mos']}={ev['depth_mos']*100:.0f}% ({ev['sigma_mos']:.1f}σ), Z_red={ev.get('Z_red')}"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: Soft vs Hard + BACKV/FRACEXP audit
    ax = axes[1, 0]
    tk = (g_pn["t"] - origin) / 1000.0
    m = (tk >= z_lo) & (tk <= z_hi)
    ax.axvspan(t0_ks, t1_ks, color="crimson", alpha=0.15)
    if "soft_cts" in g_pn and m.any():
        sr = g_pn["soft_cts"][m] / g_pn["exp"][m]
        hr_arr = g_pn["hard_cts"][m] / g_pn["exp"][m]
        sm = float(np.median(sr[sr > 0])) if (sr > 0).any() else 1.0
        hm = float(np.median(hr_arr[hr_arr > 0])) if (hr_arr > 0).any() else 1.0
        ax.plot(tk[m], sr / sm, "o-", ms=3, color="#0077cc", label=f"Soft 0.2-2 keV (depth={ev.get('depth_soft')})")
        ax.plot(tk[m], hr_arr / hm, "s-", ms=3, color="#cc3311", label=f"Hard 2-12 keV (depth={ev.get('depth_hard')})")
    ax2 = ax.twinx()
    if m.any():
        ax2.plot(tk[m], g_pn["min_fracexp"][m], "--", color="green", lw=1.0, alpha=0.7, label="FRACEXP")
        ax2.plot(tk[m], g_pn["bkg_ratio"][m], ":", color="purple", lw=1.0, alpha=0.7, label="BACKV/med")
        ax2.set_ylim(0, max(3.5, float(g_pn["bkg_ratio"][m].max()) * 1.2))
        ax2.set_ylabel("FRACEXP & BACKV/med", fontsize=8)
    ax.set_xlim(z_lo, z_hi)
    ax.set_xlabel("Time since obs start (ks)")
    ax.set_ylabel("Normalized Soft / Hard Rate")
    ax.set_title(f"C. Energy Dependence (ΔHR={ev.get('delta_HR')}±{ev.get('err_delta_HR')}) & Artifact Audit")
    ax.legend(fontsize=7.5, loc="upper left")
    ax2.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel D: Optical cutout (Legacy DR10 or DSS fallback)
    ax = axes[1, 1]
    ra, dec = float(rec["ra"]), float(rec["dec"])
    cut_url = f"https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra:.6f}&dec={dec:.6f}&size=200&layer=ls-dr10&pixscale=0.262"
    ok_img, img_bytes = curl_get(cut_url, timeout=20)
    if ok_img:
        try:
            im = Image.open(io.BytesIO(img_bytes))
            ax.imshow(im)
            # 5" circle = 5 / 0.262 = 19.1 px
            circ = plt.Circle((100, 100), 5.0 / 0.262, color="lime", fill=False, lw=1.6)
            ax.add_patch(circ)
            ax.set_title(f"D. Legacy DR10 (52\"×52\", 5\" circle) | RA={ra:.4f}, Dec={dec:.4f}")
        except Exception:
            ax.text(0.5, 0.5, "Cutout decode failed", ha="center", va="center")
    else:
        ax.text(0.5, 0.5, f"No Legacy DR10 image\nRA={ra:.4f}, Dec={dec:.4f}", ha="center", va="center")
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    safe = iauname.replace(" ", "_").replace("+", "p").replace("-", "m")
    out_png = DOSSIER_DIR / f"{safe}_{obs}.png"
    fig.savefig(out_png)
    plt.close(fig)
    return str(out_png)


def main() -> None:
    if not SCAN_CKPT.exists():
        raise RuntimeError(f"Missing {SCAN_CKPT}")
    rows = [json.loads(l) for l in SCAN_CKPT.read_text().splitlines() if l.strip()]
    hits = [r for r in rows if r.get("status") == "OK" and r.get("n_events", 0) > 0]
    print(f"Loaded {len(rows)} scanned obs ({len(hits)} with multi-cam dip hits)", flush=True)

    # Deduplicate by iauname, keeping highest-significance epoch (and recording n_epochs_with_dips!)
    by_src: dict[str, list[dict]] = {}
    for h in hits:
        k = h.get("iauname") or h["key"]
        by_src.setdefault(k, []).append(h)

    unique_hits = []
    for k, grp in by_src.items():
        grp.sort(key=lambda r: (r["events"][0]["n_cams"], r["events"][0]["sigma_pn"] + r["events"][0]["sigma_mos"]), reverse=True)
        best = grp[0]
        best["n_dip_epochs"] = len(grp)
        unique_hits.append(best)

    from concurrent.futures import ThreadPoolExecutor

    def vet_one(rec: dict) -> dict:
        ra, dec = float(rec["ra"]), float(rec["dec"])
        vet = {
            "simbad": query_simbad(ra, dec, 15.0),
            "gaia": query_gaia(ra, dec, 10.0),
            "vizier_cv": query_vizier("B/cb", ra, dec, 15.0),
            "vizier_mq": query_vizier("VII/294", ra, dec, 10.0),
            "vizier_hecate": query_vizier("J/MNRAS/506/1896/hecate", ra, dec, 180.0),
            "ned": query_ned(ra, dec, 0.25),
        }
        verdict, reason = classify_candidate(rec, vet)
        return {
            "iauname": rec["iauname"],
            "obs_id": rec["obs_id"],
            "pps_srcnum": rec["pps_srcnum"],
            "ra": ra,
            "dec": dec,
            "queue": rec["queue"],
            "n_dip_epochs": rec["n_dip_epochs"],
            "top_event": rec["events"][0],
            "verdict": verdict,
            "reason": reason,
            "dossier_png": None,
            "vet": vet,
            "_rec": rec,
        }

    print(f"Unique dipping sources to vet (6 parallel threads): {len(unique_hits)}", flush=True)
    vetted = []
    counts_by_verdict: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, rec_out in enumerate(ex.map(vet_one, unique_hits), 1):
            verdict = rec_out["verdict"]
            reason = rec_out["reason"]
            counts_by_verdict[verdict] = counts_by_verdict.get(verdict, 0) + 1
            raw_rec = rec_out.pop("_rec")
            if verdict.startswith(("TIER1", "TIER2")):
                rec_out["dossier_png"] = make_dossier_png(raw_rec, rec_out["vet"], verdict, reason)
            vetted.append(rec_out)
            print(f"  [{i:2d}/{len(unique_hits)}] {rec_out['iauname']:24s} -> {verdict:28s} | {reason[:95]}", flush=True)

    summary = {
        "n_scanned_obs": len(rows),
        "n_obs_with_hits": len(hits),
        "n_unique_sources": len(unique_hits),
        "verdict_counts": counts_by_verdict,
        "candidates": vetted,
    }
    VET_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== VETTING SUMMARY ===", flush=True)
    for k, v in sorted(counts_by_verdict.items()):
        print(f"  {k:32s}: {v}", flush=True)


if __name__ == "__main__":
    main()
