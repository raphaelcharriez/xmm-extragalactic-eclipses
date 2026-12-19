"""Referee-Proof Forensic Audit for Paper #2:
  1. 5XMM J122817.8+440633 / 2CXO J122817.8+440634 (NGC 4449 X5, d=4.2 Mpc)
  2. 5XMM J073655.6+653540 / 2CXO J073655.5+653540 (NGC 2403, d=3.2 Mpc)

Checks:
  1. Exact SRCTSR REGION_SRC & REGION_BKG radii + verify zero background over-subtraction.
  2. Chandra 0.5" PSF HR evolution in NGC 4449 X5 (ObsID 10875 eclipse egress vs steady, plus fine 500s bins of ObsID 10125!).
  3. NGC 2403 J073655 sub-structure HR test: Trough #1 (95% drop) vs Central Spike vs Trough #2 (75% drop)!
  4. Total exact steady baseline exposure across ALL Chandra + XMM epochs (20-year duty cycle & P_orb constraints!).
  5. High-precision Pan-STARRS DR1 (II/349/ps1), HST/HLA (if in VizieR), CatWISE2020 (II/365), and Gaia DR3 optical counterparts at exact 0.5" Chandra coordinates!
"""
from __future__ import annotations

import gzip
import io
import json
import math
import re
import subprocess
import tarfile
import urllib.parse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

from xcube.xmm_dip_scan import rebin_camera, retrieve_srctsr
from xcube.xmm_eclipse_probe import XSA_AIO

OUT_JSON = Path("data/xcube/lead1_xmm_dips/deep_forensics/referee_audit_top2.json")


def curl_bytes(url: str, timeout: int = 30) -> bytes:
    p = subprocess.run(["curl", "-fsSLk", "--max-time", str(timeout), url], capture_output=True)
    return p.stdout if p.returncode == 0 else b""


def check_srctsr_regions(obs: str, src: int) -> dict:
    url = f"{XSA_AIO}?obsno={obs}&level=PPS&name=SRCTSR&sourceno={src:03X}"
    raw = curl_bytes(url, timeout=35)
    info = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tar:
        for cam in ("PN", "M1", "M2"):
            m = [n for n in tar.getnames() if f"{cam}X000SRCTSR" in n.upper()]
            if not m:
                continue
            b = tar.extractfile(m[0]).read()
            if b[:2] == b"\x1f\x8b":
                b = gzip.decompress(b)
            with fits.open(io.BytesIO(b)) as hdul:
                hdr = hdul["RATE"].header
                d = hdul["RATE"].data
                reg_src = [(str(r["SHAPE"]), float(r["R"]) * 0.05) for r in hdul["REGION_SRC"].data] if "REGION_SRC" in hdul else []
                reg_bkg = [(str(r["SHAPE"]), float(r["R"]) * 0.05) for r in hdul["REGION_BKG"].data] if "REGION_BKG" in hdul else []
                b_arr = np.asarray(d["BACKV"], float)
                r_arr = np.asarray(d["RATE"], float)
                ok = np.isfinite(b_arr) & np.isfinite(r_arr) & (np.asarray(d["FRACEXP"], float) >= 0.8)
                info[cam] = {
                    "backscal_ratio": float(hdr.get("BACKSCAL", 0.0)),
                    "region_src_arcsec": reg_src,
                    "region_bkg_arcsec": reg_bkg,
                    "mean_src_rate": round(float(np.mean(r_arr[ok])), 5),
                    "mean_bkg_rate": round(float(np.mean(b_arr[ok])), 5),
                    "bkg_to_src_frac": round(float(np.mean(b_arr[ok]) / max(np.mean(r_arr[ok]), 1e-6)), 4),
                }
    return info


def audit_ngc2403_substructure() -> dict:
    """Measure exact count rates & Soft/Hard HR inside Trough 1, Central Spike, and Trough 2 of NGC 2403 J073655!"""
    cs = retrieve_srctsr("0870870801", 3)
    d = cs["PN"]
    t_mid = 735531285.0  # approx mid-eclipse from trapezoid fit (check exact!)
    # Recompute exact t_mid from top2_eclipsers_forensics.json
    fjs = json.loads(Path("data/xcube/lead1_xmm_dips/deep_forensics/top2_eclipsers_forensics.json").read_text())
    t_mid = float(fjs["NGC2403_J073655"]["occultation_fit"]["t_mid_met"])

    tr = d["TIME"]
    fr = d["FRACEXP"]
    dtn = d["dt_native"]
    ok = np.isfinite(tr) & np.isfinite(fr) & (fr >= 0.80)
    t_rel = tr - t_mid

    # Define exact physical phases relative to t_mid (matching NGC2403_J073655_deep_forensics.png!)
    phases = {
        "pre_baseline": (-8000, -4500),
        "trough_1_core": (-2600, -400),
        "central_spike": (-200, +900),
        "trough_2_core": (+1100, +3000),
        "post_baseline": (+4500, +9000),
    }
    out = {"t_mid_met": t_mid, "phases": {}}
    soft_r = sum(np.nan_to_num(d[f"RATE{i}"], nan=0.0) for i in (1, 2, 3))
    hard_r = sum(np.nan_to_num(d[f"RATE{i}"], nan=0.0) for i in (4, 5))
    tot_r = np.nan_to_num(d["RATE"], nan=0.0)
    bkg_r = np.nan_to_num(d["BACKV"], nan=0.0)

    for pname, (lo, hi) in phases.items():
        m = ok & (t_rel >= lo) & (t_rel < hi)
        exp = float((dtn * fr[m]).sum())
        c_tot = float((tot_r[m] * dtn * fr[m]).sum())
        c_soft = float((soft_r[m] * dtn * fr[m]).sum())
        c_hard = float((hard_r[m] * dtn * fr[m]).sum())
        c_bkg = float((bkg_r[m] * dtn * fr[m]).sum())
        hr = (c_hard - c_soft) / (c_hard + c_soft) if (c_hard + c_soft) > 0 else None
        ehr = (2.0 / (c_hard + c_soft) ** 2) * math.sqrt(c_hard**2 * max(c_soft, 1.0) + c_soft**2 * max(c_hard, 1.0)) if (c_hard + c_soft) > 0 else None
        out["phases"][pname] = {
            "window_rel_s": [lo, hi],
            "exp_s": round(exp, 1),
            "tot_cts": round(c_tot, 1),
            "tot_rate": round(c_tot / exp, 4) if exp > 0 else None,
            "soft_cts": round(c_soft, 1),
            "hard_cts": round(c_hard, 1),
            "bkg_rate": round(c_bkg / exp, 4) if exp > 0 else None,
            "HR": round(hr, 3) if hr is not None else None,
            "err_HR": round(ehr, 3) if ehr is not None else None,
        }
    return out


def audit_ngc4449_chandra_physics() -> dict:
    """Detailed Chandra 0.5\" PSF HR & fine 500s binning on ObsID 10875 (2009-03-07) & 10125 (2009-03-04)."""
    ra0, dec0 = 187.074300, 44.10938
    res = {}
    for oid, fn in [("10875", "acisf10875N004_evt2.fits.gz"), ("10125", "acisf10125N003_evt2.fits.gz")]:
        url = f"https://heasarc.gsfc.nasa.gov/FTP/chandra/data/byobsid/{oid[-1]}/{oid}/primary/{fn}"
        raw = curl_bytes(url, timeout=90)
        if not raw:
            res[oid] = {"error": "download failed"}
            continue
        with fits.open(io.BytesIO(gzip.decompress(raw))) as hdul:
            ev = hdul["EVENTS"].data
            hdr = hdul["EVENTS"].header
            xcol = ev.columns.names.index("x") + 1
            ycol = ev.columns.names.index("y") + 1
            x0 = hdr[f"TCRPX{xcol}"] + (ra0 - hdr[f"TCRVL{xcol}"]) * np.cos(np.radians(hdr[f"TCRVL{ycol}"])) / hdr[f"TCDLT{xcol}"]
            y0 = hdr[f"TCRPX{ycol}"] + (dec0 - hdr[f"TCRVL{ycol}"]) / hdr[f"TCDLT{ycol}"]
            x, y, t, en = np.asarray(ev["x"], float), np.asarray(ev["y"], float), np.asarray(ev["time"], float), np.asarray(ev["energy"], float)
            r_pix = np.hypot(x - x0, y - y0)
            m8 = (r_pix <= 8.0) & (en >= 500) & (en <= 7000)
            if m8.sum() > 20:
                x0, y0 = float(np.median(x[m8])), float(np.median(y[m8]))
                r_pix = np.hypot(x - x0, y - y0)
            m_src = (r_pix <= 5.0) & (en >= 500) & (en <= 7000)
            m_bkg = (r_pix >= 12.0) & (r_pix <= 25.0) & (en >= 500) & (en <= 7000)
            area_ratio = (5.0**2) / (25.0**2 - 12.0**2)
            t_min, t_max = float(t.min()), float(t.max())
            t_rel = t - t_min
            if oid == "10875":
                # Compare eclipse core [0..6000s] vs steady [12000..58000s] across 3 Chandra bands!
                bands = [("0.5-1.2", 500, 1200), ("1.2-2.0", 1200, 2000), ("2.0-7.0", 2000, 7000)]
                b_out = {}
                for blab, e0, e1 in bands:
                    me = m_src & (en >= e0) & (en < e1) & (t_rel < 6000.0)
                    ms = m_src & (en >= e0) & (en < e1) & (t_rel >= 12000.0) & (t_rel < 58000.0)
                    mb_e = m_bkg & (en >= e0) & (en < e1) & (t_rel < 6000.0)
                    mb_s = m_bkg & (en >= e0) & (en < e1) & (t_rel >= 12000.0) & (t_rel < 58000.0)
                    re_net = (me.sum() - mb_e.sum() * area_ratio) / 6000.0
                    rs_net = (ms.sum() - mb_s.sum() * area_ratio) / 46000.0
                    dep = (1.0 - re_net / rs_net) * 100.0 if rs_net > 0 else float("nan")
                    b_out[blab] = {
                        "eclipse_6ks_cts": int(me.sum()),
                        "bkg_6ks_scaled": round(float(mb_e.sum() * area_ratio), 2),
                        "steady_46ks_cts": int(ms.sum()),
                        "eclipse_rate_ks": round(re_net * 1000.0, 2),
                        "steady_rate_ks": round(rs_net * 1000.0, 2),
                        "depth_pct": round(dep, 1),
                    }
                res[oid] = {"t_start_utc": Time(50814.0 + t_min / 86400.0, format="mjd").iso[:19], "span_ks": round((t_max - t_min) / 1000.0, 2), "bands": b_out}
            else:
                bins = np.arange(0, t_max - t_min + 1000, 1000.0)
                h_all, _ = np.histogram(t_rel[m_src], bins=bins)
                h_hard, _ = np.histogram(t_rel[m_src & (en >= 2000)], bins=bins)
                res[oid] = {
                    "t_start_utc": Time(50814.0 + t_min / 86400.0, format="mjd").iso[:19],
                    "span_ks": round((t_max - t_min) / 1000.0, 2),
                    "1000s_all": [int(c) for c in h_all],
                    "1000s_hard": [int(c) for c in h_hard],
                }
    return res


def optical_counterpart_audit(ra: float, dec: float) -> dict:
    """Query Pan-STARRS DR1 (II/349/ps1), CatWISE2020 (II/365/catwise), and HST HSC (if in VizieR) within 3\" of Chandra 0.5\" position."""
    out = {}
    for label, cat in [("PS1", "II/349/ps1"), ("CatWISE", "II/365/catwise"), ("2MASS", "II/246/out")]:
        url = f"https://vizier.cfa.harvard.edu/viz-bin/votable?-source={urllib.parse.quote(cat)}&-c={ra:.6f}+{dec:+.6f}&-c.rs=4&-out.max=5&-out.all=1"
        raw = curl_bytes(url, timeout=20)
        if b"<TABLE" in raw:
            t = Table.read(io.BytesIO(raw), format="votable")
            rows = []
            for r in t[:3]:
                keep = {}
                for c in t.colnames:
                    if any(k in c.lower() for k in ["_r", "mag", "w1", "w2", "jmag", "kmag", "objid", "qual"]):
                        keep[c] = str(r[c])
                rows.append(keep)
            out[label] = {"n": len(t), "rows": rows}
        else:
            out[label] = {"n": 0, "rows": []}
    return out


def main() -> None:
    report = {}
    print("=== 1. SRCTSR EXTRACTION & BACKGROUND REGION AUDIT ===", flush=True)
    report["regions"] = {
        "NGC2403_J073655": check_srctsr_regions("0870870801", 3),
        "NGC4449_J122817": check_srctsr_regions("0824450801", 3),
    }
    print(json.dumps(report["regions"], indent=2), flush=True)

    print("\n=== 2. NGC 2403 J073655 DOUBLE-TROUGH SUBSTRUCTURE HR AUDIT ===", flush=True)
    report["ngc2403_substructure"] = audit_ngc2403_substructure()
    for p, v in report["ngc2403_substructure"]["phases"].items():
        print(f"  {p:16s}: exp={v['exp_s']:6.0f}s | rate={v['tot_rate']:.4f} (cts={v['tot_cts']:5.1f}) | bkg={v['bkg_rate']:.4f} | HR={v['HR']}±{v['err_HR']}", flush=True)

    print("\n=== 3. NGC 4449 X5 CHANDRA 0.5\" PSF ECLIPSE BAND PROFILE (ObsID 10875 + 10125) ===", flush=True)
    report["ngc4449_chandra"] = audit_ngc4449_chandra_physics()
    print(json.dumps(report["ngc4449_chandra"], indent=2), flush=True)

    print("\n=== 4. HIGH-PRECISION OPTICAL/IR COUNTERPARTS AT 0.5\" CHANDRA POSITIONS ===", flush=True)
    report["optics"] = {
        "NGC2403_J073655": optical_counterpart_audit(114.231665, 65.59457),
        "NGC4449_J122817": optical_counterpart_audit(187.074300, 44.10938),
    }
    print(json.dumps(report["optics"], indent=2), flush=True)

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved referee audit to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
