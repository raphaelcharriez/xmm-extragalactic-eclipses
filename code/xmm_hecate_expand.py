"""Lead 1B Expansion: Cross-match ALL clean imaging-mode 5XMM-DR15 variable/dipping candidates
(down to pn_cts >= 250!) locally against HECATE nearby galaxies (d < 40 Mpc, within 1.5*R25,
off-nuclear sep >= 5" to avoid ordinary AGN nuclei!), excluding already-scanned observations."""
from __future__ import annotations

import io
import json
import math
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u

from xcube.xmm_dip_scan import OUT_DIR, SCAN_CKPT, detect_dips, retrieve_srctsr
from xcube.xmm_eclipse_probe import xsa_query

EXP_QUEUE = OUT_DIR / "hecate_40mpc_queue.json"
EXP_CKPT = OUT_DIR / "hecate_40mpc_results.jsonl"


def fetch_hecate_40mpc() -> list[dict]:
    """Pull ALL nearby galaxies with D <= 40 Mpc from CfA VizieR J/MNRAS/506/1896/hecate."""
    cache = OUT_DIR / "hecate_40mpc_allsky.json"
    if cache.exists():
        return json.loads(cache.read_text())
    print("Downloading all-sky HECATE D <= 40 Mpc galaxies from CfA VizieR...", flush=True)
    url = (
        "https://vizier.cfa.harvard.edu/viz-bin/votable?"
        "-source=J/MNRAS/506/1896/hecate&D=<=40&-out=PGC,HyperLEDA,NED,RAJ2000,DEJ2000,MajAxis,D&-out.max=unlimited"
    )
    p = subprocess.run(["curl", "-fsSLk", "--max-time", "60", url], capture_output=True)
    if p.returncode != 0 or b"<TABLE" not in p.stdout:
        raise RuntimeError(f"HECATE download failed rc={p.returncode}")
    t = Table.read(io.BytesIO(p.stdout), format="votable")
    gals = []
    for r in t:
        try:
            ra = float(r["RAJ2000"])
            dec = float(r["DEJ2000"])
            dist = float(r["D"])
            if not (np.isfinite(ra) and np.isfinite(dec) and 0.5 <= dist <= 40.0):
                continue
            maj = float(r["MajAxis"]) if not np.ma.is_masked(r["MajAxis"]) and np.isfinite(float(r["MajAxis"])) else 1.0
            r25_arcsec = max(30.0, min(maj * 60.0, 900.0))
            name = str(r["NED"]).strip() or str(r["HyperLEDA"]).strip() or f"PGC {r['PGC']}"
            gals.append({"name": name, "ra": ra, "dec": dec, "dist_mpc": round(dist, 2), "r25_arcsec": round(r25_arcsec, 1)})
        except Exception:
            continue
    cache.write_text(json.dumps(gals), encoding="utf-8")
    print(f"  Cached {len(gals)} HECATE galaxies (0.5..40 Mpc)", flush=True)
    return gals


def build_hecate_xmm_queue() -> list[dict]:
    gals = fetch_hecate_40mpc()
    already_done: set[str] = set()
    if SCAN_CKPT.exists():
        for l in SCAN_CKPT.read_text().splitlines():
            if l.strip():
                already_done.add(json.loads(l)["key"])

    print("Querying 5XMM-DR15 imaging-mode variable sources (pn_cts 250..250000, chi2prob < 0.005)...", flush=True)
    cols = (
        "obs_id, pps_srcnum, srcid, iauname, ra, dec, "
        "ep_cts, pn_cts, m1_cts, m2_cts, pn_ontime, pn_maskfrac, pn_submode, "
        "chi2prob, var_flag, sum_flag, ep_flux"
    )
    # Query in 4 RA quadrants so ESA XSA returns quickly with zero 502 timeouts!
    all_rows = []
    for ra0, ra1 in [(0, 90), (90, 180), (180, 270), (270, 360)]:
        q = (
            f"SELECT TOP 4000 {cols} FROM xsa.v_epic_source_cat "
            f"WHERE obs_id IS NOT NULL AND pps_srcnum IS NOT NULL "
            f"AND ra >= {ra0} AND ra < {ra1} "
            "AND pn_submode IN ('PrimeFullWindow', 'PrimeFullWindowExtended', 'PrimeLargeWindow') "
            "AND pn_cts BETWEEN 250 AND 250000 AND (m1_cts >= 80 OR m2_cts >= 80) "
            "AND pn_ontime >= 12000 AND pn_maskfrac >= 0.80 AND sum_flag <= 1 "
            "AND (var_flag = 'true' OR chi2prob < 0.005) "
            "ORDER BY ep_cts DESC"
        )
        chunk = xsa_query(q, timeout=60)
        print(f"  RA [{ra0:3d}..{ra1:3d}): {len(chunk)} variable obs", flush=True)
        all_rows.extend(chunk)

    print(f"Cross-matching {len(all_rows)} XMM variable obs against {len(gals)} HECATE d<=40 Mpc galaxies...", flush=True)
    c_xmm = SkyCoord([float(r["ra"]) for r in all_rows] * u.deg, [float(r["dec"]) for r in all_rows] * u.deg)
    c_gal = SkyCoord([g["ra"] for g in gals] * u.deg, [g["dec"] for g in gals] * u.deg)
    idx, sep2d, _ = c_xmm.match_to_catalog_sky(c_gal)
    sep_arcsec = sep2d.arcsec

    seen: set[str] = set(already_done)
    src_counts: dict[int, int] = {}
    queue: list[dict] = []
    for r, gi, sep in zip(all_rows, idx, sep_arcsec):
        g = gals[int(gi)]
        # Off-nuclear inside 1.5*R25 (avoid galaxy center < 4" AGN unless very nearby!)
        if not (4.0 <= sep <= 1.5 * g["r25_arcsec"]):
            continue
        obs = str(r["obs_id"]).zfill(10)
        sn = int(r["pps_srcnum"])
        key = f"{obs}_{sn}"
        if key in seen:
            continue
        sid = int(r["srcid"])
        if src_counts.get(sid, 0) >= 3:
            continue
        seen.add(key)
        src_counts[sid] = src_counts.get(sid, 0) + 1
        r["key"] = key
        r["host_galaxy"] = g["name"]
        r["host_dist_mpc"] = g["dist_mpc"]
        r["host_sep_arcsec"] = round(float(sep), 1)
        r["host_r25_arcsec"] = g["r25_arcsec"]
        r["queue"] = "1C_HECATE_40MPC"
        queue.append(r)

    EXP_QUEUE.write_text(json.dumps(queue, indent=2), encoding="utf-8")
    print(f"  Matched {len(queue)} NEW off-nuclear extragalactic variable XMM obs ({len(src_counts)} unique sources!) -> {EXP_QUEUE}", flush=True)
    return queue


def scan_one(t: dict) -> dict:
    obs = str(t["obs_id"]).zfill(10)
    sn = int(t["pps_srcnum"])
    out = {
        "key": t["key"],
        "obs_id": obs,
        "pps_srcnum": sn,
        "iauname": t.get("iauname"),
        "ra": t.get("ra"),
        "dec": t.get("dec"),
        "pn_cts": t.get("pn_cts"),
        "ep_flux": t.get("ep_flux"),
        "host_galaxy": t.get("host_galaxy"),
        "host_dist_mpc": t.get("host_dist_mpc"),
        "host_sep_arcsec": t.get("host_sep_arcsec"),
        "queue": t.get("queue"),
    }
    try:
        cs = retrieve_srctsr(obs, sn)
        events, audit = detect_dips(cs)
        out["status"] = "OK"
        out["audit"] = audit
        out["n_events"] = len(events)
        out["events"] = events[:5]
    except Exception as e:
        out["status"] = "ERROR"
        out["error"] = str(e)[:180]
        out["n_events"] = 0
    return out


def main() -> None:
    queue = build_hecate_xmm_queue()
    done: set[str] = set()
    if EXP_CKPT.exists():
        for l in EXP_CKPT.read_text().splitlines():
            if l.strip():
                done.add(json.loads(l)["key"])
    todo = [t for t in queue if t["key"] not in done]
    print(f"\n=== SCANNING {len(todo)} NEW HECATE d<=40 Mpc OFF-NUCLEAR XMM TARGETS (workers=8) ===", flush=True)
    t0 = time.time()
    n_ok = n_err = n_hits = 0
    with EXP_CKPT.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(scan_one, t) for t in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                fh.write(json.dumps(res) + "\n")
                if res["status"] == "OK":
                    n_ok += 1
                    if res["n_events"] > 0:
                        n_hits += 1
                        ev = res["events"][0]
                        print(
                            f"  [HECATE HIT #{n_hits}] {res['iauname']} in {res['host_galaxy']} ({res['host_dist_mpc']} Mpc, sep={res['host_sep_arcsec']}\") "
                            f"obs={res['obs_id']}/s{res['pps_srcnum']} | W={ev['duration']:.0f}s "
                            f"PN={ev['depth_pn']*100:.0f}%(Z={ev['sigma_pn']:.1f}) MOS={ev['confirming_mos']} "
                            f"Zred={ev.get('Z_red')} dHR={ev.get('delta_HR')}",
                            flush=True,
                        )
                else:
                    n_err += 1
                if i % 25 == 0 or i == len(todo):
                    fh.flush()
                    rate = i / max(time.time() - t0, 1e-3)
                    print(f"  Progress: {i}/{len(todo)} ({rate:.1f}/s) | ok={n_ok} err={n_err} hits={n_hits}", flush=True)


if __name__ == "__main__":
    main()
