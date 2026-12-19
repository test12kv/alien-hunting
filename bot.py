import os
import sys
import time
import random
from datetime import datetime, timezone
import numpy as np
from scipy.stats import skew
import matplotlib
matplotlib.use("Agg")  # Headless mode for GitHub Actions servers
import matplotlib.pyplot as plt
import requests
import lightkurve as lk
import gspread
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Observations
from astroquery.vizier import Vizier

# Force unbuffered stdout so GitHub Actions prints logs in real time
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

SHEET_NAME = "Alien Hunter Mission Control"  # <-- Must match your Google Sheet title!
CREDS_FILE = "service_account.json"
PLOT_DIR = "anomaly_plots"
MAX_STARS_PER_CYCLE = 10
AUTO_REFILL_COUNT = 10
MIN_TMAG = 6.5  # Skip super-bright stars (<6.5 mag) that saturate TESS pixels & cause bleed trails

# Harvard CfA mirrors first (CDS Strasbourg has been timing out / returning 404 from CI runners)
VIZIER_MIRRORS = [
    "vizier.cfa.harvard.edu",
    "vizier.nao.ac.jp",
    "vizier.cds.unistra.fr",
]
SIMBAD_TAPS = [
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
]
HTTP_HEADERS = {"User-Agent": "alien-hunter-bot/1.0 (lightkurve survey)"}

os.makedirs(PLOT_DIR, exist_ok=True)


def _clean_val(val):
    """Normalize None, masked numpy values, bytes, and placeholder strings."""
    if val is None or np.ma.is_masked(val):
        return None
    if hasattr(val, "value"):
        val = val.value
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="replace")
    if isinstance(val, str):
        s = val.strip()
        if s in ("", "--", "nan", "NaN", "None"):
            return None
        return s
    try:
        if isinstance(val, (float, np.floating)) and not np.isfinite(val):
            return None
    except Exception:
        pass
    return val


def _safe_float(val):
    v = _clean_val(val)
    if v is None:
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def fetch_lightcurve(target_name):
    """Fetch up to 4 uniform segments from Kepler (for KIC stars) or TESS SPOC."""
    is_kic = target_name.upper().startswith("KIC")

    if is_kic:
        search = lk.search_lightcurve(target_name, mission="Kepler", author="Kepler", exptime=1800)
        if len(search) == 0:
            search = lk.search_lightcurve(target_name, mission="TESS", author="SPOC", exptime=120)
    else:
        search = lk.search_lightcurve(target_name, mission="TESS", author="SPOC", exptime=120)
        if len(search) == 0:
            search = lk.search_lightcurve(target_name, mission="TESS", author="SPOC")
        if len(search) == 0:
            search = lk.search_lightcurve(target_name, mission="Kepler", author="Kepler", exptime=1800)

    if len(search) == 0:
        return None, None, None, None, "No SPOC/Kepler Data"

    subset = search[-4:] if (is_kic and len(search) > 4) else search[:4]
    lc_coll = subset.download_all(quality_bitmask="hard")
    if lc_coll is None or len(lc_coll) == 0:
        return None, None, None, None, "Download Failed"

    first_lc = lc_coll[0]

    # Block stars bright enough to saturate TESS's CCD sensor
    tmag = first_lc.meta.get("TESSMAG")
    if tmag is None:
        tmag = first_lc.meta.get("KEPMAG")
    tmag_val = _safe_float(tmag)
    if tmag_val is not None and tmag_val < MIN_TMAG:
        return None, None, None, None, f"Too Bright / Saturated (mag {tmag_val:.2f})"

    ra, dec = None, None
    try:
        ra_cand = _safe_float(subset.table["s_ra"][0])
        dec_cand = _safe_float(subset.table["s_dec"][0])
        if ra_cand is not None and dec_cand is not None:
            ra, dec = ra_cand, dec_cand
    except Exception:
        pass

    if ra is None or dec is None:
        ra = _safe_float(first_lc.meta.get("RA_OBJ", getattr(first_lc, "ra", None)))
        dec = _safe_float(first_lc.meta.get("DEC_OBJ", getattr(first_lc, "dec", None)))

    lc = lc_coll.stitch().remove_nans()
    return lc, lc_coll, ra, dec, "OK"


def trim_gap_edges(lc, gap_threshold_days=0.2, trim_days=0.4, min_segment_days=2.0):
    """Drop short isolated glitch islands (<2d) and trim 0.4d glare zones off every edge."""
    order = np.argsort(lc.time.value)
    lc = lc[order]
    t = lc.time.value

    gap_indices = np.where(np.diff(t) > gap_threshold_days)[0]
    bounds = np.concatenate(([0], gap_indices + 1, [len(t)]))
    keep = np.zeros(len(t), dtype=bool)

    for start, end in zip(bounds[:-1], bounds[1:]):
        seg_t = t[start:end]
        if (seg_t[-1] - seg_t[0]) < min_segment_days:
            continue
        keep[start:end] = (seg_t >= seg_t[0] + trim_days) & (seg_t <= seg_t[-1] - trim_days)

    return lc[keep]


def check_sky_glare(lc_coll, lc_clean, t_dip):
    """Non-destructive check for sap_bkg spikes or gap-edge ramps around the deepest dip."""
    warnings = []

    try:
        tc = lc_clean.time.value
        gaps = np.where(np.diff(tc) > 0.2)[0]
        edges = [tc[0], tc[-1]]
        for g in gaps:
            edges.extend([tc[g], tc[g + 1]])
        if float(np.min(np.abs(np.array(edges) - t_dip))) < 0.5:
            warnings.append("WARN: Near Gap Edge")
    except Exception:
        pass

    try:
        for seg in lc_coll:
            st = np.asarray(seg.time.value, dtype=float)
            if len(st) == 0 or not (np.nanmin(st) - 0.2 <= t_dip <= np.nanmax(st) + 0.2):
                continue
            if "sap_bkg" not in seg.colnames:
                break

            bkg = np.asarray(seg["sap_bkg"].value, dtype=float)
            flx = np.asarray(seg.flux.value, dtype=float)
            good = np.isfinite(st) & np.isfinite(bkg) & np.isfinite(flx)
            st, bkg, flx = st[good], bkg[good], flx[good]

            dip_win = np.abs(st - t_dip) <= 0.15
            ref_win = (np.abs(st - t_dip) >= 0.4) & (np.abs(st - t_dip) <= 1.5)
            if dip_win.sum() >= 5 and ref_win.sum() >= 20:
                bkg_ref = float(np.median(bkg[ref_win]))
                bkg_mad = float(np.median(np.abs(bkg[ref_win] - bkg_ref))) + 1e-9
                bkg_peak = float(np.max(bkg[dip_win]))
                bkg_sigma = (bkg_peak - bkg_ref) / (1.4826 * bkg_mad)
                bkg_pct = ((bkg_peak - bkg_ref) / max(abs(bkg_ref), 1e-9)) * 100.0

                corr = 0.0
                corr_win = np.abs(st - t_dip) <= 0.3
                if corr_win.sum() >= 10 and np.std(flx[corr_win]) > 0 and np.std(bkg[corr_win]) > 0:
                    corr = float(np.corrcoef(flx[corr_win], bkg[corr_win])[0, 1])

                if (bkg_sigma >= 5.0 and bkg_pct >= 3.0) or (bkg_pct >= 15.0) or (corr <= -0.5 and bkg_sigma >= 4.0):
                    warnings.append(f"WARN: Sky Glare +{bkg_pct:.0f}% ({bkg_sigma:.0f}σ)")
            break
    except Exception as e:
        print(f"    [Glare chk err] {e}")

    return " | ".join(warnings) if warnings else "Clean Sky"


def _tap_query(endpoint, adql, timeout=20):
    r = requests.get(
        endpoint,
        params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
        headers=HTTP_HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    js = r.json()
    cols = [m["name"] for m in js.get("metadata", [])]
    return [dict(zip(cols, row)) for row in js.get("data", [])]


def _vizier_cone(catalog, coord, radius_arcsec=15.0, row_limit=3):
    """Query VizieR across mirrors via VOTable (bypasses tapvizier timeouts)."""
    global VIZIER_MIRRORS
    last_err = None
    for server in list(VIZIER_MIRRORS):
        try:
            v = Vizier(columns=["*"], row_limit=row_limit)
            v.VIZIER_SERVER = server
            v.TIMEOUT = 20
            tables = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog=catalog)
            if VIZIER_MIRRORS[0] != server:
                VIZIER_MIRRORS = [server] + [m for m in VIZIER_MIRRORS if m != server]
            if tables and len(tables) > 0:
                t = tables[0]
                return [{col: _clean_val(t[col][i]) for col in t.colnames} for i in range(len(t))]
            return []
        except Exception as e:
            print(f"    [VizieR {server} err] {e}")
            last_err = e
    raise last_err


def _simbad_query(adql, timeout=20):
    """Query SIMBAD TAP across mirrors, promoting whichever mirror works."""
    global SIMBAD_TAPS
    last_err = None
    for url in list(SIMBAD_TAPS):
        try:
            rows = _tap_query(url, adql, timeout=timeout)
            if SIMBAD_TAPS[0] != url:
                SIMBAD_TAPS = [url] + [u_ for u_ in SIMBAD_TAPS if u_ != url]
            return rows
        except Exception as e:
            print(f"    [SIMBAD {url} err] {e}")
            last_err = e
    raise last_err


def lookup_star_catalogs(target_name, ra=None, dec=None):
    """Query NASA TOI, AAVSO VSX, TESS EBs, ASAS-SN, Gaia DR3, and SIMBAD."""
    notes = []
    errors = []
    upper = target_name.upper().strip()
    tic_num = upper.replace("TIC", "").strip() if upper.startswith("TIC") else None

    coord = None
    ra_deg = _safe_float(ra)
    dec_deg = _safe_float(dec)
    if ra_deg is not None and dec_deg is not None:
        try:
            coord = SkyCoord(ra_deg, dec_deg, unit="deg")
        except Exception:
            coord = None

    print(f"    [Lookup] {target_name} @ ra={ra_deg}, dec={dec_deg}")

    # 1. NASA Exoplanet Archive (TOIs / Confirmed Planets)
    if tic_num and tic_num.isdigit():
        try:
            url = (
                "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
                f"?query=select+toi,tfopwg_disp,pl_orbper+from+toi+where+tid={tic_num}&format=json"
            )
            r = requests.get(url, headers=HTTP_HEADERS, timeout=20)
            if r.status_code == 200:
                data = r.json()
                if data:
                    d = data[0]
                    disp = _clean_val(d.get("tfopwg_disp")) or "?"
                    per = _safe_float(d.get("pl_orbper"))
                    per_str = f", P={per:.2f}d" if per is not None else ""
                    notes.append(f"TOI-{d.get('toi')} ({disp}{per_str})")
            else:
                print(f"    [Lookup TOI HTTP {r.status_code}]")
                errors.append(f"TOI-{r.status_code}")
        except Exception as e:
            print(f"    [Lookup TOI err] {e}")
            errors.append("TOI")

    if coord is not None:
        # 2. LIVE AAVSO VSX API (radius in degrees: 0.0056 deg ≈ 20 arcsec)
        try:
            r = requests.get(
                "https://www.aavso.org/vsx/index.php",
                params={
                    "view": "api.list",
                    "ra": f"{ra_deg:.6f}",
                    "dec": f"{dec_deg:.6f}",
                    "radius": "0.0056",
                    "format": "json",
                },
                headers=HTTP_HEADERS,
                timeout=20,
            )
            if r.status_code == 200:
                js = r.json()
                vsx_root = js.get("VSXObjects") if isinstance(js, dict) else None
                objs = vsx_root.get("VSXObject", []) if isinstance(vsx_root, dict) else []
                if isinstance(objs, dict):
                    objs = [objs]
                valid_objs = []
                for o in objs:
                    o_ra = _safe_float(o.get("RA2000"))
                    o_dec = _safe_float(o.get("Declination2000"))
                    if o_ra is not None and o_dec is not None:
                        sep = coord.separation(SkyCoord(o_ra, o_dec, unit="deg")).arcsec
                        valid_objs.append((sep, o))
                if valid_objs:
                    sep, best = min(valid_objs, key=lambda x: x[0])
                    p_val = _safe_float(best.get("Period"))
                    per_str = f", P={p_val:.2f}d" if p_val is not None else ""
                    vtype = _clean_val(best.get("VariabilityType")) or "?"
                    notes.append(f"VSX: {best.get('Name')} [{vtype}{per_str}, {sep:.1f}\"]")
            else:
                print(f"    [Lookup VSX HTTP {r.status_code}]")
                errors.append(f"VSX-{r.status_code}")
        except Exception as e:
            print(f"    [Lookup VSX err] {e}")
            errors.append("VSX")

        # 3. TESS EB Catalog (Prsa+ 2022) via VizieR mirror cone search
        try:
            rows = _vizier_cone("J/ApJS/258/16/tess-ebs", coord, radius_arcsec=15.0, row_limit=1)
            if rows:
                row = rows[0]
                per_val = next((_safe_float(row.get(k)) for k in ("Per", "Period", "P0") if _safe_float(row.get(k)) is not None), None)
                per_str = f" (P={per_val:.2f}d)" if per_val is not None else ""
                notes.append(f"TESS EB{per_str}")
        except Exception as e:
            print(f"    [Lookup TESS-EB err] {e}")
            errors.append("TESS-EB")

        # 4. TESS Ten Thousand EB Catalog (Kostov+ 2025)
        try:
            rows = _vizier_cone("J/ApJS/279/50/table2", coord, radius_arcsec=15.0, row_limit=1)
            if rows:
                notes.append("TESS-10k EB")
        except Exception as e:
            print(f"    [Lookup TESS-10k err] {e}")
            errors.append("TESS-10k")

        # 5. ASAS-SN Variable Stars (II/366/catalog)
        try:
            rows = _vizier_cone("II/366/catalog", coord, radius_arcsec=15.0, row_limit=3)
            if rows:
                row = rows[0]
                a_id = _clean_val(row.get("ASASSN-V")) or _clean_val(row.get("Name")) or "ASAS-SN"
                a_type = _clean_val(row.get("Type")) or "?"
                p_val = _safe_float(row.get("Per"))
                per_str = f", P={p_val:.2f}d" if p_val is not None else ""
                notes.append(f"ASAS-SN: {a_id} [{a_type}{per_str}]")
        except Exception as e:
            print(f"    [Lookup ASAS-SN err] {e}")
            errors.append("ASAS-SN")

        # 6. Gaia DR3 Eclipsing Binaries (I/358/veb) & Variables (I/358/vclassre)
        try:
            rows = _vizier_cone("I/358/veb", coord, radius_arcsec=10.0, row_limit=1)
            if rows:
                f_val = _safe_float(rows[0].get("Freq"))
                per_str = f" (P={1.0 / f_val:.2f}d)" if f_val and f_val > 0 else ""
                notes.append(f"Gaia DR3 EB{per_str}")
            else:
                rows2 = _vizier_cone("I/358/vclassre", coord, radius_arcsec=10.0, row_limit=1)
                if rows2:
                    cls = _clean_val(rows2[0].get("Class")) or "?"
                    notes.append(f"Gaia DR3 Var [{cls}]")
        except Exception as e:
            print(f"    [Lookup Gaia err] {e}")
            errors.append("Gaia")

        # 7. SIMBAD (TAP cone search with mirror fallback; check all 5 rows for non-generic otype)
        try:
            rows = _simbad_query(
                f"SELECT TOP 5 main_id, otype, ra, dec FROM basic "
                f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, 0.0042))"
            )
            ranked = []
            for rw in rows:
                s_ra = _safe_float(rw.get("ra"))
                s_dec = _safe_float(rw.get("dec"))
                if s_ra is not None and s_dec is not None:
                    sep = coord.separation(SkyCoord(s_ra, s_dec, unit="deg")).arcsec
                    ranked.append((sep, rw))
            ranked.sort(key=lambda x: x[0])
            for sep, cand in ranked:
                otype = _clean_val(cand.get("otype"))
                if otype and otype != "*":
                    notes.append(f"SIMBAD: {cand.get('main_id')} [{otype}, {sep:.1f}\"]")
                    break
        except Exception as e:
            print(f"    [Lookup SIMBAD err] {e}")
            errors.append("SIMBAD")
    else:
        errors.append("NO-COORDS")

    if notes:
        return " | ".join(notes)
    if errors:
        return f"LOOKUP FAILED ({', '.join(errors)})"
    return "UNCATALOGED / UNKNOWN!"


def analyze_star(target_name):
    lc, lc_coll, ra, dec, status = fetch_lightcurve(target_name)
    if lc is None:
        return {"verdict": status, "is_anomaly": False}

    if len(lc) < 500:
        return {"verdict": "Too Short", "is_anomaly": False}

    if np.nanmedian(lc.flux.value) <= 0:
        return {"verdict": "Too Faint / Bad Flux", "is_anomaly": False}

    lc_clean = lc.remove_outliers(sigma_upper=4, sigma_lower=np.inf)
    lc_clean = trim_gap_edges(lc_clean, gap_threshold_days=0.2, trim_days=0.4, min_segment_days=2.0)
    if len(lc_clean) < 500:
        return {"verdict": "Too Short After Trim", "is_anomaly": False}

    t_vals = lc_clean.time.value
    dt_days = float(np.nanmedian(np.diff(t_vals)))
    target_win = int(5.0 / max(dt_days, 1e-4))
    max_win = len(lc_clean) - 1 if len(lc_clean) % 2 == 0 else len(lc_clean) - 2
    win = min(target_win, max_win, 5001)
    if win % 2 == 0:
        win -= 1
    win = max(win, 51)

    flat_lc = lc_clean.flatten(window_length=win)
    flux = flat_lc.flux.value

    median = np.median(flux)
    mad = np.median(np.abs(flux - median)) + 1e-9
    sigma_noise = float(1.4826 * mad)

    if sigma_noise > 0.03:
        return {
            "verdict": "Too Noisy / Faint",
            "is_anomaly": False,
            "min_sigma": 0.0,
            "skew": 0.0,
            "period": 0.0,
            "active_transits": 0,
            "rem_sigma": 0.0,
        }

    flux_skew = float(skew(flux))
    min_sigma = float((median - np.min(flux)) / sigma_noise)

    if min_sigma < 6.0 or flux_skew > -1.0:
        return {
            "verdict": "Normal",
            "is_anomaly": False,
            "min_sigma": round(min_sigma, 2),
            "skew": round(flux_skew, 2),
            "period": 0.0,
            "active_transits": 0,
            "rem_sigma": round(min_sigma, 2),
        }

    # Pick the largest contiguous observing block to avoid multi-hundred-day gap aliasing
    t_all = flat_lc.time.value
    block_gaps = np.where(np.diff(t_all) > 30.0)[0]
    block_bounds = np.concatenate(([0], block_gaps + 1, [len(t_all)]))
    best_slice = max(
        (slice(s, e) for s, e in zip(block_bounds[:-1], block_bounds[1:])),
        key=lambda sl: sl.stop - sl.start,
    )
    anchor_lc = flat_lc[best_slice]
    anchor_base = float(np.nanmax(anchor_lc.time.value) - np.nanmin(anchor_lc.time.value))
    max_p = min(25.0, max(1.0, anchor_base * 0.8))

    # Stage 1: Uniform FREQUENCY grid on anchor block (fast, gap-free)
    freqs_init = np.linspace(1.0 / max_p, 1.0 / 0.6, 3000)
    periods_init = (1.0 / freqs_init)[::-1]
    durs = [0.05, 0.1, 0.2, 0.4, 0.55]
    durs_init = [d for d in durs if d < float(periods_init[0]) * 0.8] or [min(0.05, float(periods_init[0]) * 0.4)]
    bls_init = anchor_lc.to_periodogram(method="bls", period=periods_init, duration=durs_init)
    p_init = float(bls_init.period_at_max_power.value)
    dur_init = float(bls_init.duration_at_max_power.value)

    # Stage 2: Fine frequency refinement on FULL light curve (keeps phase aligned across 700d+ gaps)
    full_base = float(np.nanmax(t_all) - np.nanmin(t_all))
    best_bls = bls_init
    best_power = -1.0
    for mult in (0.5, 1.0, 2.0):
        p_cand = p_init * mult
        if p_cand < 0.5 or p_cand > 30.0:
            continue
        f_center = 1.0 / p_cand
        df_half = max(0.02 * f_center, 0.5 / max(anchor_base, 1.0))
        df_step = max(0.15 * dur_init / max(full_base * p_cand, 1.0), (2.0 * df_half) / 2500.0)
        n_pts = int(np.clip(np.ceil(2.0 * df_half / df_step), 300, 2500))
        f_lo = max(1.0 / 35.0, f_center - df_half)
        f_hi = min(1.0 / 0.4, f_center + df_half)
        p_fine = (1.0 / np.linspace(f_lo, f_hi, n_pts))[::-1]
        p_min_fine = float(p_fine[0])
        d_fine = [d for d in durs if d < p_min_fine * 0.8] or [min(0.05, p_min_fine * 0.4)]
        bls_try = flat_lc.to_periodogram(method="bls", period=p_fine, duration=d_fine)
        pwr = float(np.nanmax(bls_try.power.value))
        if pwr > best_power:
            best_power = pwr
            best_bls = bls_try

    bls = best_bls
    best_period = float(bls.period_at_max_power.value)
    best_dur = float(bls.duration_at_max_power.value)
    best_t0 = float(bls.transit_time_at_max_power.value)

    stats = bls.compute_stats(
        bls.period_at_max_power,
        bls.duration_at_max_power,
        bls.transit_time_at_max_power,
    )
    ll = np.nan_to_num(stats["per_transit_log_likelihood"])
    max_ll = np.max(ll) if len(ll) > 0 else 0.0
    active_transits = int(np.sum(ll > 0.25 * max_ll)) if max_ll > 0 else 0

    mask = flat_lc.create_transit_mask(
        period=best_period, transit_time=best_t0, duration=best_dur * 2.2
    )
    rem_flux = flux[~mask]
    if len(rem_flux) > 100:
        rem_med = np.median(rem_flux)
        rem_mad = np.median(np.abs(rem_flux - rem_med)) + 1e-9
        rem_sigma = float((rem_med - np.min(rem_flux)) / (1.4826 * rem_mad))
    else:
        rem_sigma = 0.0

    if active_transits >= 2 and rem_sigma < 5.0:
        base_verdict = "Periodic (Planet/Binary)"
        is_anomaly = False
    elif active_transits >= 2 and len(rem_flux) > 200:
        # Phase-locked secondary eclipse check (handles eccentric EBs & multi-year gaps)
        is_secondary_eb = False
        try:
            rem_t = flat_lc.time.value[~mask]
            idx_min = int(np.argmin(rem_flux))
            sec_t0 = float(rem_t[idx_min])
            mask2 = flat_lc.create_transit_mask(
                period=best_period, transit_time=sec_t0, duration=best_dur * 2.2
            )
            sec_dip_mask = mask2 & (flux < median - 5.0 * sigma_noise)
            sec_dip_cycles = np.unique(
                np.floor((flat_lc.time.value[sec_dip_mask] - sec_t0 + 0.5 * best_period) / best_period).astype(int)
            )
            rem_flux2 = flux[~(mask | mask2)]
            if len(sec_dip_cycles) >= 2 and len(rem_flux2) > 100:
                r2_med = np.median(rem_flux2)
                r2_mad = np.median(np.abs(rem_flux2 - r2_med)) + 1e-9
                rem_sigma2 = float((r2_med - np.min(rem_flux2)) / (1.4826 * r2_mad))
                if rem_sigma2 < 5.0:
                    is_secondary_eb = True
                    rem_sigma = rem_sigma2
        except Exception:
            pass

        if is_secondary_eb:
            base_verdict = "Periodic Binary (Primary+Secondary)"
            is_anomaly = False
        else:
            base_verdict = "APERIODIC ANOMALY"
            is_anomaly = True
    else:
        base_verdict = "APERIODIC ANOMALY"
        is_anomaly = True

    cat_note = lookup_star_catalogs(target_name, ra=ra, dec=dec)
    verdict = f"{base_verdict} | {cat_note}"

    plot_path = ""
    catalog_info = ""
    is_uncataloged_periodic = (not is_anomaly) and (cat_note == "UNCATALOGED / UNKNOWN!")

    if is_anomaly or is_uncataloged_periodic:
        t_dip = float(flat_lc.time.value[np.argmin(flux)])
        glare_note = check_sky_glare(lc_coll, lc_clean, t_dip)
        catalog_info = f"{cat_note} | [{glare_note}]"

        safe_name = target_name.replace(" ", "_")
        if is_anomaly:
            plot_path = os.path.join(PLOT_DIR, f"{safe_name}.png")
            ax = flat_lc.scatter(label="Flattened Flux", s=2, color="black")
            ax.set_title(
                f"{target_name} | {base_verdict}\n"
                f"Dip: {min_sigma:.1f}σ | Skew: {flux_skew:.2f} | Residual: {rem_sigma:.1f}σ"
            )
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()
        else:
            verdict = f"{base_verdict} | {catalog_info}"
            plot_path = os.path.join(PLOT_DIR, f"{safe_name}_periodic.png")
            fig, axes = plt.subplots(2, 1, figsize=(10, 7))
            flat_lc.scatter(ax=axes[0], label="Flattened Flux", s=2, color="black")
            axes[0].set_title(
                f"{target_name} | {base_verdict} | UNCATALOGED\n"
                f"Dip: {min_sigma:.1f}σ | Skew: {flux_skew:.2f} | P={best_period:.4f}d | "
                f"N={active_transits} | Res: {rem_sigma:.1f}σ | {glare_note}"
            )
            folded = flat_lc.fold(period=best_period, epoch_time=best_t0)
            folded.scatter(ax=axes[1], label="Phase-Folded", s=3, color="navy")
            axes[1].set_title(f"Folded at P = {best_period:.4f} d (t0 = {best_t0:.4f})")
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

    return {
        "verdict": verdict,
        "is_anomaly": is_anomaly,
        "min_sigma": round(min_sigma, 2),
        "skew": round(flux_skew, 2),
        "period": round(best_period, 3),
        "active_transits": active_transits,
        "rem_sigma": round(rem_sigma, 2),
        "plot_path": plot_path,
        "catalog_info": catalog_info,
    }


def auto_refill_queue(queue_ws, existing_targets, rows=None, count=10, max_sector_tries=5):
    """Refill queue directly into A:B below the last used row, retrying multiple sectors."""
    chosen = []
    tried = set()
    print("Queue empty! Fetching fresh TESS SPOC stars...")

    for _ in range(max_sector_tries):
        choices = [s for s in range(1, 71) if s not in tried]
        if not choices:
            break
        sector = random.choice(choices)
        tried.add(sector)
        print(f"  Trying Sector {sector}...")
        try:
            obs = Observations.query_criteria(
                obs_collection="TESS",
                provenance_name="SPOC",
                sequence_number=sector,
                dataproduct_type="timeseries",
            )
        except Exception as e:
            print(f"    [MAST sector {sector} err] {e}")
            continue

        if obs is None or len(obs) == 0:
            print(f"    No observations returned for Sector {sector}.")
            continue

        candidates = []
        for t in obs["target_name"]:
            t_str = str(t).strip()
            if t_str.isdigit():
                tic_name = f"TIC {t_str}"
                if tic_name not in existing_targets:
                    candidates.append(tic_name)

        candidates = list(dict.fromkeys(candidates))
        if not candidates:
            print(f"    No new candidates in Sector {sector}.")
            continue

        chosen = random.sample(candidates, min(count, len(candidates)))
        break

    if not chosen:
        print("  Could not find any new candidates after retrying sectors.")
        return 0

    if rows is None:
        rows = queue_ws.get_all_values()
    last_used_row = 1
    for idx, r in enumerate(rows, start=1):
        if any(cell.strip() for cell in r):
            last_used_row = idx

    next_row = last_used_row + 1
    end_row = next_row + len(chosen) - 1
    if end_row > queue_ws.row_count:
        queue_ws.add_rows(end_row - queue_ws.row_count)

    queue_ws.update(
        range_name=f"A{next_row}:B{end_row}",
        values=[[t, "Pending"] for t in chosen],
        value_input_option="USER_ENTERED",
    )
    print(f"  Added {len(chosen)} new stars to Queue (A{next_row}:B{end_row}).")
    return len(chosen)


def run_cycle():
    gc = gspread.service_account(filename=CREDS_FILE)
    sh = gc.open(SHEET_NAME)
    queue_ws = sh.worksheet("Queue")
    anom_ws = sh.worksheet("Anomalies")

    rows = queue_ws.get_all_values()
    existing_targets = {r[0].strip() for r in rows[1:] if len(r) > 0 and r[0].strip()}

    pending_rows = []
    for row_idx in range(2, len(rows) + 1):
        row = rows[row_idx - 1]
        target = row[0].strip() if len(row) > 0 else ""
        status = row[1].strip().lower() if len(row) > 1 else ""
        if target and status == "pending":
            pending_rows.append((row_idx, target))

    if not pending_rows:
        added = auto_refill_queue(queue_ws, existing_targets, rows=rows, count=AUTO_REFILL_COUNT)
        if added == 0:
            return
        rows = queue_ws.get_all_values()
        pending_rows = [
            (i, rows[i - 1][0].strip())
            for i in range(2, len(rows) + 1)
            if len(rows[i - 1]) > 1 and rows[i - 1][1].strip().lower() == "pending"
        ]

    batch = pending_rows[:MAX_STARS_PER_CYCLE]
    for row_idx, target in batch:
        print(f"Scanning {target}...")
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        try:
            res = analyze_star(target)
            queue_ws.update(
                range_name=f"B{row_idx}:I{row_idx}",
                values=[[
                    "Done",
                    res["verdict"],
                    res.get("min_sigma", ""),
                    res.get("skew", ""),
                    res.get("period", ""),
                    res.get("active_transits", ""),
                    res.get("rem_sigma", ""),
                    now_str,
                ]],
                value_input_option="USER_ENTERED",
            )

            if res["is_anomaly"]:
                print(f"  [!] APERIODIC ANOMALY FOUND: {target} ({res['catalog_info']})")
                anom_ws.append_row(
                    values=[
                        target,
                        now_str,
                        res["min_sigma"],
                        res["skew"],
                        res["period"],
                        res["active_transits"],
                        res["rem_sigma"],
                        res["plot_path"],
                        res["catalog_info"],
                    ],
                    value_input_option="USER_ENTERED",
                )
            else:
                print(f"  -> {res['verdict']}")
                if res.get("plot_path"):
                    print(f"  [Plot] Saved uncataloged periodic plot: {res['plot_path']}")

        except Exception as e:
            print(f"  [Error] {target}: {e}")
            queue_ws.update(
                range_name=f"B{row_idx}:C{row_idx}",
                values=[["Error", str(e)[:120]]],
                value_input_option="USER_ENTERED",
            )

        time.sleep(1.5)


if __name__ == "__main__":
    run_cycle()
