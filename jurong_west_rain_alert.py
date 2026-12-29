#!/usr/bin/env python3
"""
Jurong West Laundry Rain-Alert Telegram Bot (Cloud / GitHub Actions Edition)
===========================================================================
Stateless-friendly Python + Pillow watcher designed for GitHub Actions (or any
cron runner) with Secret GitHub Gist state persistence (and local JSON fallback).

Features:
- Plain-English 3-tier laundry verdict (BRING IN CLOTHES NOW / HEADS UP / ALL CLEAR)
- NEA 70 km radar PNG pixel decoding (Pillow) with dynamic boundaryBox metadata
- 8-neighbor connected-blob speckle filter (eliminates 1-2 px clutter noise)
- 4.5 km full-circle inner trigger + 90-degree 10 km upwind wedge outer trigger
- 2-frame persistence for marginal light-only echoes & "getting closer" outer filter
- NEA 2-hour Jurong West forecast + nearby/upwind rain-gauge triangulation
- 25-minute smart cooldown (bypassed on escalation or >= 1.5 km approach)
- 8-hour Laundry Mode auto-pause (SGT / UTC+8)
- Cropped radar snapshot with crosshair, 4.5 km amber ring, 10 km ring, and upwind wedge
- Telegram commands: /out, /in, /check, /status, /help (locked to TELEGRAM_CHAT_ID)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Configuration (populated via GitHub Actions Secrets / environment variables)
# ---------------------------------------------------------------------------
SGT = timezone(timedelta(hours=8))

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
DATA_GOV_API_KEY = os.environ.get("DATA_GOV_API_KEY", "").strip()

# Default to central Jurong West if HOME_LAT / HOME_LON secrets are omitted
HOME_LAT = float(os.environ.get("HOME_LAT", "1.3404"))
HOME_LON = float(os.environ.get("HOME_LON", "103.7090"))

# Secret GitHub Gist persistence (falls back to local JSON if unset)
GIST_ID = os.environ.get("GIST_ID", "").strip()
GIST_TOKEN = os.environ.get("GIST_TOKEN", "").strip()
GIST_FILENAME = os.environ.get("GIST_FILENAME", "rain_watcher_state.json")
LOCAL_STATE_PATH = Path(os.environ.get("LOCAL_STATE_PATH", "rain_watcher_state.json"))

# Detection geometry & thresholds
INNER_RADIUS_KM = 4.5
OUTER_RADIUS_KM = 10.0
UPWIND_HALF_ANGLE_DEG = 45.0  # 90-degree total upwind wedge
GAUGE_RADIUS_KM = 10.0

MIN_BLOB_PIXELS = 8           # Discard disconnected clutter smaller than 8 px
MIN_MOD_HEAVY_BLOB_PX = 4     # Smaller solid blob allowed if moderate/heavy core
LARGE_LIGHT_BLOB_PX = 18      # Large light blob alerts immediately on frame 1
INNER_MIN_PIXELS = 6
INNER_MIN_COVERAGE = 0.015
OUTER_MIN_PIXELS = 10
OUTER_MIN_COVERAGE = 0.015
OUTER_GROWTH_RATIO = 1.15     # >= 15% pixel growth counts as approaching/building
OUTER_HEAVY_KM = 7.0          # Moderate/heavy inside 7 km upwind alerts immediately

# Timing rules
LAUNDRY_AUTO_PAUSE_HOURS = 8
COOLDOWN_MINUTES = 25
COOLDOWN_APPROACH_KM = 1.5    # Break cooldown if rain moves >= 1.5 km closer

# NEA API endpoints (data.gov.sg v2 + v1 forecast fallback)
NEA_BASE = "https://api-open.data.gov.sg/v2/real-time/api"
NEA_RADAR_70KM_URL = f"{NEA_BASE}/weather-radar-images/70km"
NEA_WIND_DIR_URL = f"{NEA_BASE}/wind-direction"
NEA_WIND_SPEED_URL = f"{NEA_BASE}/wind-speed"
NEA_RAINFALL_URL = f"{NEA_BASE}/rainfall"
NEA_FORECAST_2H_URL = f"{NEA_BASE}/two-hr-forecast"
NEA_FORECAST_2H_V1_URL = "https://api.data.gov.sg/v1/environment/2-hour-weather-forecast"

# Fallback NEA 70 km radar geographic bounds (centered on Changi 1.34911, 103.972583)
DEFAULT_RADAR_BOUNDS = {
    "lat_min": 0.71968,
    "lat_max": 1.97854,
    "lon_min": 103.342685,
    "lon_max": 104.602481,
}

LEVEL_NAMES = {0: "Clear", 1: "Light", 2: "Moderate", 3: "Heavy"}
WET_FORECAST_KEYWORDS = ("rain", "shower", "thundery", "drizzle", "storm")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "JurongWestRainWatcher/2.2"})


# ---------------------------------------------------------------------------
# HTTP Helper
# ---------------------------------------------------------------------------
def http_get_json(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 15,
    retries: int = 2,
) -> Dict[str, Any]:
    req_headers = dict(headers or {})
    if url.startswith(NEA_BASE) and DATA_GOV_API_KEY:
        req_headers["x-api-key"] = DATA_GOV_API_KEY

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = SESSION.get(url, headers=req_headers, params=params, timeout=timeout)
            if resp.status_code == 429 and attempt < retries:
                time.sleep(3.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {retries + 1} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Lightweight State Persistence (Secret GitHub Gist + Local Fallback)
# ---------------------------------------------------------------------------
def default_state() -> Dict[str, Any]:
    return {
        "laundry_out": False,
        "laundry_expires_at": None,
        "last_update_id": 0,
        "last_alert_at": None,
        "last_alert_level": 0,
        "last_alert_closest_km": None,
        "prev_frame": None,
        "last_poll_at": None,
    }


class StateStore:
    """Persists bot state in a Secret GitHub Gist (or local file if Gist env vars unset)."""

    def __init__(self) -> None:
        self.use_gist = bool(GIST_ID and GIST_TOKEN)
        self._initial_snapshot: str = ""

    def _gist_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {GIST_TOKEN}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def load(self) -> Dict[str, Any]:
        state = default_state()
        if self.use_gist:
            url = f"https://api.github.com/gists/{GIST_ID}"
            resp = SESSION.get(url, headers=self._gist_headers(), timeout=15)
            resp.raise_for_status()
            files = resp.json().get("files", {})
            if GIST_FILENAME in files and files[GIST_FILENAME].get("content"):
                try:
                    loaded = json.loads(files[GIST_FILENAME]["content"])
                    if isinstance(loaded, dict):
                        state.update(loaded)
                except json.JSONDecodeError:
                    pass
        elif LOCAL_STATE_PATH.exists():
            try:
                loaded = json.loads(LOCAL_STATE_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state.update(loaded)
            except (json.JSONDecodeError, OSError):
                pass

        self._initial_snapshot = json.dumps(state, sort_keys=True)
        return state

    def save_if_changed(self, state: Dict[str, Any], force: bool = False) -> bool:
        serialized = json.dumps(state, sort_keys=True)
        if not force and serialized == self._initial_snapshot:
            return False

        pretty = json.dumps(state, indent=2, sort_keys=True)
        if self.use_gist:
            url = f"https://api.github.com/gists/{GIST_ID}"
            payload = {"files": {GIST_FILENAME: {"content": pretty}}}
            resp = SESSION.patch(
                url, headers=self._gist_headers(), json=payload, timeout=15
            )
            resp.raise_for_status()
        else:
            LOCAL_STATE_PATH.write_text(pretty, encoding="utf-8")

        self._initial_snapshot = serialized
        return True


# ---------------------------------------------------------------------------
# Geospatial Helpers
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing (0=N, 90=E, 180=S, 270=W) from point 1 to point 2."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def angular_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def compass_label(deg: Optional[float]) -> str:
    if deg is None:
        return "N/A"
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int((deg + 22.5) // 45) % 8]


# ---------------------------------------------------------------------------
# NEA Real-Time Weather Fetchers
# ---------------------------------------------------------------------------
def _extract_station_readings(
    payload: Dict[str, Any],
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    data = payload.get("data", payload)
    stations_list = data.get("stations") or []
    stations = {}
    for st in stations_list:
        sid = st.get("id")
        loc = st.get("location") or st.get("labelLocation") or st.get("label_location") or {}
        if sid and "latitude" in loc and "longitude" in loc:
            stations[sid] = {
                "id": sid,
                "name": st.get("name", sid),
                "lat": float(loc["latitude"]),
                "lon": float(loc["longitude"]),
            }

    readings_blocks = data.get("readings") or data.get("items") or []
    latest_data: List[Dict[str, Any]] = []
    if readings_blocks:
        latest_data = readings_blocks[0].get("data") or readings_blocks[0].get("readings") or []
    return stations, latest_data


def fetch_wind() -> Dict[str, Any]:
    """Returns nearest wind direction (deg FROM which wind blows) and speed (kt)."""
    result: Dict[str, Any] = {"dir_deg": None, "speed_kt": None, "station": "Unknown"}
    try:
        wd_json = http_get_json(NEA_WIND_DIR_URL)
        stations, readings = _extract_station_readings(wd_json)
        best_dist = float("inf")
        best_sid = None
        for r in readings:
            sid = r.get("stationId") or r.get("station_id")
            val = r.get("value")
            if sid in stations and val is not None:
                st = stations[sid]
                d = haversine_km(HOME_LAT, HOME_LON, st["lat"], st["lon"])
                if d < best_dist:
                    best_dist = d
                    best_sid = sid
                    result["dir_deg"] = float(val)
                    result["station"] = st["name"]

        time.sleep(0.3)
        ws_json = http_get_json(NEA_WIND_SPEED_URL)
        ws_stations, ws_readings = _extract_station_readings(ws_json)
        ws_map = {
            (r.get("stationId") or r.get("station_id")): r.get("value")
            for r in ws_readings
        }
        if best_sid and ws_map.get(best_sid) is not None:
            result["speed_kt"] = float(ws_map[best_sid])
        else:
            best_ws_dist = float("inf")
            for sid, val in ws_map.items():
                if sid in ws_stations and val is not None:
                    st = ws_stations[sid]
                    d = haversine_km(HOME_LAT, HOME_LON, st["lat"], st["lon"])
                    if d < best_ws_dist:
                        best_ws_dist = d
                        result["speed_kt"] = float(val)
    except Exception as exc:
        print(f"[WARN] Wind fetch error: {exc}", file=sys.stderr)
    return result


def fetch_wet_gauges(wind_dir_deg: Optional[float]) -> List[Dict[str, Any]]:
    """Returns nearby/upwind rain gauges within GAUGE_RADIUS_KM with rainfall > 0 mm."""
    wet: List[Dict[str, Any]] = []
    try:
        rf_json = http_get_json(NEA_RAINFALL_URL)
        stations, readings = _extract_station_readings(rf_json)
        for r in readings:
            sid = r.get("stationId") or r.get("station_id")
            val = r.get("value")
            if sid in stations and val is not None and float(val) > 0.0:
                st = stations[sid]
                dist = haversine_km(HOME_LAT, HOME_LON, st["lat"], st["lon"])
                if dist <= GAUGE_RADIUS_KM:
                    brg = bearing_deg(HOME_LAT, HOME_LON, st["lat"], st["lon"])
                    is_upwind = (
                        wind_dir_deg is not None
                        and angular_diff_deg(brg, wind_dir_deg) <= UPWIND_HALF_ANGLE_DEG
                    )
                    wet.append(
                        {
                            "name": st["name"],
                            "dist_km": round(dist, 1),
                            "mm": round(float(val), 2),
                            "upwind": is_upwind,
                        }
                    )
        wet.sort(key=lambda g: (not g["upwind"], g["dist_km"]))
    except Exception as exc:
        print(f"[WARN] Rainfall gauge fetch error: {exc}", file=sys.stderr)
    return wet


def _extract_forecast_for_area(payload: Dict[str, Any], area_name: str) -> Optional[str]:
    data = payload.get("data", payload)
    items = data.get("items") or data.get("records") or []
    forecasts: List[Dict[str, Any]] = []
    if items and isinstance(items, list):
        forecasts = items[0].get("forecasts") or []
    elif isinstance(data.get("forecasts"), list):
        forecasts = data["forecasts"]

    for entry in forecasts:
        if (entry.get("area") or "").strip().lower() == area_name.lower():
            return entry.get("forecast")
    return None


def fetch_2h_forecast(area_name: str = "Jurong West") -> Dict[str, Any]:
    """Returns 2-hour NEA forecast text and wet boolean for Jurong West (v2 with v1 fallback)."""
    result = {"area": area_name, "forecast": "Unknown", "wet": False}
    for url in (NEA_FORECAST_2H_URL, NEA_FORECAST_2H_V1_URL):
        try:
            fc_json = http_get_json(url)
            text = _extract_forecast_for_area(fc_json, area_name)
            if text:
                result["forecast"] = text
                result["wet"] = any(k in text.lower() for k in WET_FORECAST_KEYWORDS)
                return result
        except Exception as exc:
            print(f"[WARN] 2h forecast fetch error ({url}): {exc}", file=sys.stderr)
    return result


def _find_bbox_dict(obj: Any) -> Optional[Any]:
    """Recursively searches NEA radar response for boundaryBox / boundingBox / bbox / bounds."""
    if isinstance(obj, dict):
        for key in ("boundaryBox", "boundary_box", "boundingBox", "bounding_box", "bbox", "bounds"):
            if key in obj and obj[key]:
                return obj[key]
        for v in obj.values():
            if isinstance(v, (dict, list)):
                found = _find_bbox_dict(v)
                if found is not None:
                    return found
    elif isinstance(obj, list):
        for item in obj[:2]:
            found = _find_bbox_dict(item)
            if found is not None:
                return found
    return None


def _parse_radar_bounds(payload: Dict[str, Any]) -> Dict[str, float]:
    """Extracts lat/lon bounding box from NEA radar API metadata with 70 km fallback."""
    bounds = dict(DEFAULT_RADAR_BOUNDS)
    bbox = _find_bbox_dict(payload)
    if isinstance(bbox, list) and len(bbox) == 4:
        vals = [float(v) for v in bbox]
        if vals[0] > 90:
            bounds = {"lon_min": vals[0], "lat_min": vals[1], "lon_max": vals[2], "lat_max": vals[3]}
        else:
            bounds = {"lat_min": vals[0], "lon_min": vals[1], "lat_max": vals[2], "lon_max": vals[3]}
    elif isinstance(bbox, dict):
        ul = bbox.get("upperLeft") or bbox.get("upper_left") or bbox.get("northWest") or bbox.get("north_west") or {}
        lr = bbox.get("lowerRight") or bbox.get("lower_right") or bbox.get("southEast") or bbox.get("south_east") or {}
        sw = bbox.get("southWest") or bbox.get("south_west") or {}
        ne = bbox.get("northEast") or bbox.get("north_east") or {}
        if ul and lr:
            bounds = {
                "lat_max": float(ul.get("latitude", ul.get("lat", bounds["lat_max"]))),
                "lon_min": float(ul.get("longitude", ul.get("lon", bounds["lon_min"]))),
                "lat_min": float(lr.get("latitude", lr.get("lat", bounds["lat_min"]))),
                "lon_max": float(lr.get("longitude", lr.get("lon", bounds["lon_max"]))),
            }
        elif sw and ne:
            bounds = {
                "lat_min": float(sw.get("latitude", sw.get("lat", bounds["lat_min"]))),
                "lon_min": float(sw.get("longitude", sw.get("lon", bounds["lon_min"]))),
                "lat_max": float(ne.get("latitude", ne.get("lat", bounds["lat_max"]))),
                "lon_max": float(ne.get("longitude", ne.get("lon", bounds["lon_max"]))),
            }
        else:
            bounds["lat_min"] = float(bbox.get("minLat", bbox.get("lat_min", bbox.get("south", bounds["lat_min"]))))
            bounds["lat_max"] = float(bbox.get("maxLat", bbox.get("lat_max", bbox.get("north", bounds["lat_max"]))))
            bounds["lon_min"] = float(bbox.get("minLon", bbox.get("lon_min", bbox.get("west", bounds["lon_min"]))))
            bounds["lon_max"] = float(bbox.get("maxLon", bbox.get("lon_max", bbox.get("east", bounds["lon_max"]))))
    return bounds


def fetch_70km_radar() -> Tuple[Image.Image, str, Dict[str, float]]:
    """Fetches latest NEA 70 km radar PNG, its ISO timestamp, and geo bounds."""
    payload = http_get_json(NEA_RADAR_70KM_URL)
    data = payload.get("data", payload)
    items = data.get("items") or data.get("records") or data.get("images") or []
    if not items:
        raise RuntimeError("NEA 70 km radar API returned no items")

    latest = items[0]
    img_url = (
        latest.get("url")
        or latest.get("imageUrl")
        or latest.get("image_url")
        or (latest.get("image") or {}).get("url")
    )
    if not img_url:
        raise RuntimeError(f"Could not locate presigned radar URL in payload: {list(latest.keys())}")

    timestamp = (
        latest.get("timestamp")
        or latest.get("datetime")
        or latest.get("updatedTimestamp")
        or datetime.now(SGT).isoformat(timespec="seconds")
    )
    bounds = _parse_radar_bounds(payload)

    img_resp = SESSION.get(img_url, timeout=20)
    img_resp.raise_for_status()
    img = Image.open(io.BytesIO(img_resp.content)).convert("RGBA")
    return img, timestamp, bounds


# ---------------------------------------------------------------------------
# Radar Pixel Classification & Connected-Blob Speckle Filter
# ---------------------------------------------------------------------------
def classify_rain_pixel(r: int, g: int, b: int, a: int) -> int:
    if a < 80:
        return 0
    if max(r, g, b) - min(r, g, b) < 28:
        return 0

    if (r >= 200 and g <= 150) or (r >= 180 and b >= 140 and g <= 100):
        return 3
    if (r >= 180 and g >= 160 and b <= 110) or (g >= 200 and r <= 160 and b <= 90):
        return 2
    if (g >= 110 and b >= 110 and r <= 90) or (g >= 115 and r <= 80 and b <= 110):
        return 1
    return 0


def latlon_to_xy(
    lat: float, lon: float, width: int, height: int, bounds: Dict[str, float]
) -> Tuple[float, float]:
    x = (lon - bounds["lon_min"]) / (bounds["lon_max"] - bounds["lon_min"]) * (width - 1)
    y = (bounds["lat_max"] - lat) / (bounds["lat_max"] - bounds["lat_min"]) * (height - 1)
    return x, y


def xy_to_latlon(
    x: int, y: int, width: int, height: int, bounds: Dict[str, float]
) -> Tuple[float, float]:
    lon = bounds["lon_min"] + (x / (width - 1)) * (bounds["lon_max"] - bounds["lon_min"])
    lat = bounds["lat_max"] - (y / (height - 1)) * (bounds["lat_max"] - bounds["lat_min"])
    return lat, lon


def analyze_radar(
    img: Image.Image,
    bounds: Dict[str, float],
    wind_dir_deg: Optional[float],
) -> Dict[str, Any]:
    w, h = img.size
    px = img.load()
    home_x, home_y = latlon_to_xy(HOME_LAT, HOME_LON, w, h, bounds)

    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * math.cos(math.radians(HOME_LAT))
    pad_km = OUTER_RADIUS_KM + 1.5
    x_min = max(0, int(latlon_to_xy(HOME_LAT, HOME_LON - pad_km / km_per_deg_lon, w, h, bounds)[0]))
    x_max = min(w - 1, int(latlon_to_xy(HOME_LAT, HOME_LON + pad_km / km_per_deg_lon, w, h, bounds)[0]))
    y_min = max(0, int(latlon_to_xy(HOME_LAT + pad_km / km_per_deg_lat, HOME_LON, w, h, bounds)[1]))
    y_max = min(h - 1, int(latlon_to_xy(HOME_LAT - pad_km / km_per_deg_lat, HOME_LON, w, h, bounds)[1]))

    raw_levels: Dict[Tuple[int, int], int] = {}
    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            r, g, b, a = px[x, y]
            lvl = classify_rain_pixel(r, g, b, a)
            if lvl > 0:
                raw_levels[(x, y)] = lvl

    visited = set()
    denoised: Dict[Tuple[int, int], int] = {}
    blobs: List[Dict[str, Any]] = []
    rejected_clutter = 0

    for seed in raw_levels:
        if seed in visited:
            continue
        comp: List[Tuple[int, int]] = []
        q = deque([seed])
        visited.add(seed)
        max_lvl = 0
        mod_heavy = 0
        while q:
            cx, cy = q.popleft()
            comp.append((cx, cy))
            lvl = raw_levels[(cx, cy)]
            if lvl > max_lvl:
                max_lvl = lvl
            if lvl >= 2:
                mod_heavy += 1
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in raw_levels and nb not in visited:
                        visited.add(nb)
                        q.append(nb)

        keep = len(comp) >= MIN_BLOB_PIXELS or (
            mod_heavy >= 1 and len(comp) >= MIN_MOD_HEAVY_BLOB_PX
        )
        if keep:
            for pt in comp:
                denoised[pt] = raw_levels[pt]
            blobs.append(
                {
                    "size": len(comp),
                    "max_level": max_lvl,
                    "mod_heavy_pixels": mod_heavy,
                }
            )
        else:
            rejected_clutter += len(comp)

    blobs.sort(key=lambda b: b["size"], reverse=True)

    inner_total = 0
    inner_rain = 0
    inner_raw = 0
    inner_max_lvl = 0
    inner_closest = None

    outer_total = 0
    outer_rain = 0
    outer_max_lvl = 0
    outer_closest = None

    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            lat, lon = xy_to_latlon(x, y, w, h, bounds)
            dist = haversine_km(HOME_LAT, HOME_LON, lat, lon)
            if dist > OUTER_RADIUS_KM:
                continue

            if dist <= INNER_RADIUS_KM:
                inner_total += 1
                if (x, y) in raw_levels:
                    inner_raw += 1
                lvl = denoised.get((x, y), 0)
                if lvl > 0:
                    inner_rain += 1
                    inner_max_lvl = max(inner_max_lvl, lvl)
                    if inner_closest is None or dist < inner_closest:
                        inner_closest = dist
            else:
                brg = bearing_deg(HOME_LAT, HOME_LON, lat, lon)
                in_wedge = (
                    wind_dir_deg is None
                    or angular_diff_deg(brg, wind_dir_deg) <= UPWIND_HALF_ANGLE_DEG
                )
                if in_wedge:
                    outer_total += 1
                    lvl = denoised.get((x, y), 0)
                    if lvl > 0:
                        outer_rain += 1
                        outer_max_lvl = max(outer_max_lvl, lvl)
                        if outer_closest is None or dist < outer_closest:
                            outer_closest = dist

    return {
        "home_xy": (home_x, home_y),
        "raw_inner": inner_raw,
        "denoised_inner": inner_rain,
        "rejected_clutter": rejected_clutter,
        "blobs": blobs[:5],
        "largest_blob_px": blobs[0]["size"] if blobs else 0,
        "inner": {
            "pixels": inner_rain,
            "coverage": inner_rain / inner_total if inner_total else 0.0,
            "max_level": inner_max_lvl,
            "closest_km": round(inner_closest, 1) if inner_closest is not None else None,
        },
        "outer": {
            "pixels": outer_rain,
            "coverage": outer_rain / outer_total if outer_total else 0.0,
            "max_level": outer_max_lvl,
            "closest_km": round(outer_closest, 1) if outer_closest is not None else None,
        },
    }


# ---------------------------------------------------------------------------
# Alert Decision Engine (Triangulation + 2-Frame Persistence + Smart Cooldown)
# ---------------------------------------------------------------------------
def evaluate_alert(
    radar: Dict[str, Any],
    wet_gauges: List[Dict[str, Any]],
    forecast: Dict[str, Any],
    prev_frame: Optional[Dict[str, Any]],
) -> Tuple[bool, str, int, Optional[float]]:
    """
    Returns (should_alert, plain_english_reason, max_level, closest_km).
    """
    inner = radar["inner"]
    outer = radar["outer"]
    corroborated = bool(wet_gauges) or bool(forecast.get("wet"))

    inner_triggered = (
        inner["pixels"] >= INNER_MIN_PIXELS or inner["coverage"] >= INNER_MIN_COVERAGE
    )
    if inner_triggered:
        lvl = inner["max_level"]
        closest = inner["closest_km"]
        where = "right over your block" if (closest is not None and closest <= 0.8) else f"about {closest} km from your block"
        if lvl >= 2:
            return (
                True,
                f"{LEVEL_NAMES[lvl]} rain is {where}.",
                lvl,
                closest,
            )
        prev_inner_px = (prev_frame or {}).get("inner_pixels", 0)
        persisted = prev_inner_px >= INNER_MIN_PIXELS
        if corroborated or radar["largest_blob_px"] >= LARGE_LIGHT_BLOB_PX or persisted:
            extra = " (confirmed by nearby sensors/forecast)" if corroborated else " (persisting across frames)"
            return (
                True,
                f"Light rain is {where}{extra}.",
                lvl,
                closest,
            )

    outer_triggered = (
        outer["pixels"] >= OUTER_MIN_PIXELS or outer["coverage"] >= OUTER_MIN_COVERAGE
    )
    if outer_triggered:
        lvl = outer["max_level"]
        closest = outer["closest_km"]
        prev_outer_px = (prev_frame or {}).get("outer_pixels", 0)
        prev_outer_km = (prev_frame or {}).get("outer_closest_km")

        if lvl >= 2 and closest is not None and closest <= OUTER_HEAVY_KM:
            return (
                True,
                f"{LEVEL_NAMES[lvl]} rain is ~{closest} km upwind and heading your way (~10–15 mins).",
                lvl,
                closest,
            )

        moving_closer = (
            prev_outer_km is not None
            and closest is not None
            and closest <= prev_outer_km - 0.3
        )
        growing = prev_outer_px > 0 and outer["pixels"] >= prev_outer_px * OUTER_GROWTH_RATIO
        if moving_closer or growing:
            if lvl >= 2 or corroborated or prev_outer_px >= OUTER_MIN_PIXELS:
                return (
                    True,
                    f"{LEVEL_NAMES[lvl]} rain ~{closest} km upwind is moving closer to Jurong West.",
                    lvl,
                    closest,
                )

    close_gauges = [g for g in wet_gauges if g["dist_km"] <= 3.5 and g["mm"] >= 0.4]
    if close_gauges:
        g = close_gauges[0]
        return (
            True,
            f"Rain is already falling nearby at {g['name']} ({g['dist_km']} km away, {g['mm']} mm).",
            2,
            g["dist_km"],
        )

    return False, "No immediate rain threat at your block.", max(inner["max_level"], outer["max_level"]), (
        inner["closest_km"] if inner["closest_km"] is not None else outer["closest_km"]
    )


def check_smart_cooldown(
    state: Dict[str, Any],
    now: datetime,
    level: int,
    closest_km: Optional[float],
) -> Tuple[bool, str]:
    last_at_str = state.get("last_alert_at")
    if not last_at_str:
        return True, ""

    try:
        last_at = datetime.fromisoformat(last_at_str)
    except ValueError:
        return True, ""

    elapsed_min = (now - last_at).total_seconds() / 60.0
    if elapsed_min >= COOLDOWN_MINUTES:
        return True, ""

    prev_lvl = int(state.get("last_alert_level") or 0)
    prev_km = state.get("last_alert_closest_km")

    if level > prev_lvl:
        return True, f"Rain intensified ({LEVEL_NAMES.get(prev_lvl)} → {LEVEL_NAMES.get(level)})"
    if (
        prev_km is not None
        and closest_km is not None
        and (float(prev_km) - float(closest_km)) >= COOLDOWN_APPROACH_KM
    ):
        return True, f"Rain moved closer ({prev_km} km → {closest_km} km)"

    remaining = max(1, int(round(COOLDOWN_MINUTES - elapsed_min)))
    return False, f"Suppressed by {COOLDOWN_MINUTES}-min cooldown ({remaining} min left)"


# ---------------------------------------------------------------------------
# Annotated Cropped Radar Snapshot (Pillow)
# ---------------------------------------------------------------------------
def render_radar_snapshot(
    img: Image.Image,
    bounds: Dict[str, float],
    wind_dir_deg: Optional[float],
) -> bytes:
    w, h = img.size
    hx, hy = latlon_to_xy(HOME_LAT, HOME_LON, w, h, bounds)

    px_per_km_x = (w - 1) / ((bounds["lon_max"] - bounds["lon_min"]) * 111.0 * math.cos(math.radians(HOME_LAT)))
    px_per_km_y = (h - 1) / ((bounds["lat_max"] - bounds["lat_min"]) * 111.0)
    px_per_km = (px_per_km_x + px_per_km_y) / 2.0

    bg = Image.new("RGBA", img.size, (18, 24, 34, 255))
    canvas = Image.alpha_composite(bg, img)
    draw = ImageDraw.Draw(canvas)

    r_out = OUTER_RADIUS_KM * px_per_km
    draw.ellipse([hx - r_out, hy - r_out, hx + r_out, hy + r_out], outline=(120, 180, 255, 210), width=2)

    r_in = INNER_RADIUS_KM * px_per_km
    draw.ellipse([hx - r_in, hy - r_in, hx + r_in, hy + r_in], outline=(255, 190, 60, 235), width=2)

    if wind_dir_deg is not None:
        for delta in (-UPWIND_HALF_ANGLE_DEG, UPWIND_HALF_ANGLE_DEG):
            ang = math.radians((wind_dir_deg + delta) % 360.0)
            ex = hx + math.sin(ang) * r_out
            ey = hy - math.cos(ang) * r_out
            draw.line([hx, hy, ex, ey], fill=(255, 120, 120, 215), width=2)

    draw.line([hx - 6, hy, hx + 6, hy], fill=(255, 255, 255, 255), width=2)
    draw.line([hx, hy - 6, hx, hy + 6], fill=(255, 255, 255, 255), width=2)

    crop_r = int(16.0 * px_per_km)
    left = max(0, int(hx) - crop_r)
    top = max(0, int(hy) - crop_r)
    right = min(w, int(hx) + crop_r)
    bottom = min(h, int(hy) + crop_r)
    cropped = canvas.crop((left, top, right, bottom)).convert("RGB")

    if cropped.width < 480:
        scale = 480 / cropped.width
        cropped = cropped.resize(
            (int(cropped.width * scale), int(cropped.height * scale)),
            Image.Resampling.NEAREST,
        )

    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Telegram Bot Helpers
# ---------------------------------------------------------------------------
def tg_api(method: str, data: Optional[Dict[str, Any]] = None, files: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"
    for attempt in range(3):
        if files:
            for v in files.values():
                obj = v[1] if isinstance(v, tuple) and len(v) > 1 else v
                if hasattr(obj, "seek"):
                    obj.seek(0)
        try:
            resp = SESSION.post(url, data=data, files=files, timeout=20)
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    resp.raise_for_status()
    return resp.json()


def tg_send_text(text: str) -> None:
    tg_api("sendMessage", data={"chat_id": TELEGRAM_CHAT_ID, "text": text})


def tg_send_photo(photo_bytes: bytes, caption: str) -> None:
    tg_api(
        "sendPhoto",
        data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1024]},
        files={"photo": ("radar.png", photo_bytes, "image/png")},
    )


def poll_telegram_commands(state: Dict[str, Any], now: datetime) -> bool:
    want_check = False
    offset = int(state.get("last_update_id") or 0) + 1
    res = tg_api("getUpdates", data={"offset": offset, "timeout": 0, "limit": 50})
    updates = res.get("result", [])

    for upd in updates:
        uid = int(upd["update_id"])
        if uid > int(state.get("last_update_id") or 0):
            state["last_update_id"] = uid

        msg = upd.get("message") or upd.get("edited_message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        if chat_id != TELEGRAM_CHAT_ID:
            continue

        text = (msg.get("text") or "").strip().split()[0].lower() if msg.get("text") else ""
        cmd = text.split("@")[0]

        if cmd == "/out":
            expires = now + timedelta(hours=LAUNDRY_AUTO_PAUSE_HOURS)
            state["laundry_out"] = True
            state["laundry_expires_at"] = expires.isoformat(timespec="seconds")
            state["last_alert_at"] = None
            state["last_alert_level"] = 0
            state["last_alert_closest_km"] = None
            state["prev_frame"] = None
            tg_send_text(
                f"👕 Laundry Mode ON\n"
                f"I'll watch Jurong West every 5 mins and alert you if rain gets close.\n"
                f"Auto-pauses at {expires.strftime('%I:%M %p').lstrip('0')} SGT."
            )
        elif cmd == "/in":
            state["laundry_out"] = False
            state["laundry_expires_at"] = None
            state["last_alert_at"] = None
            state["last_alert_level"] = 0
            state["last_alert_closest_km"] = None
            state["prev_frame"] = None
            tg_send_text("✅ Laundry Mode OFF. Rain alerts paused.")
        elif cmd == "/check":
            want_check = True
        elif cmd == "/status":
            if state.get("laundry_out") and state.get("laundry_expires_at"):
                exp = datetime.fromisoformat(state["laundry_expires_at"]).astimezone(SGT)
                rem_min = max(0, int((exp - now).total_seconds() // 60))
                status_line = f"👕 Laundry Mode: ON (auto-pauses in {rem_min // 60}h {rem_min % 60}m at {exp.strftime('%I:%M %p').lstrip('0')})"
            else:
                status_line = "💤 Laundry Mode: OFF (send /out when hanging clothes)"
            if state.get("last_alert_at"):
                last_t = datetime.fromisoformat(state["last_alert_at"]).astimezone(SGT).strftime("%I:%M %p").lstrip("0")
                cd_line = f"Last alert sent: {last_t}"
            else:
                cd_line = "Last alert sent: None"
            tg_send_text(f"{status_line}\n{cd_line}")
        elif cmd in ("/start", "/help"):
            tg_send_text(
                "👕 Jurong West Laundry Rain Bot\n"
                "/out — Turn on rain alerts (8h auto-pause)\n"
                "/in — Turn off alerts after bringing clothes in\n"
                "/check — Instant decision & live radar map\n"
                "/status — Check if alerts are ON or OFF"
            )

    return want_check


# ---------------------------------------------------------------------------
# User-Friendly Plain-English Message Formatter
# ---------------------------------------------------------------------------
def _format_radar_time(radar_ts: str) -> str:
    try:
        dt = datetime.fromisoformat(radar_ts).astimezone(SGT)
        return dt.strftime("%I:%M %p").lstrip("0")
    except ValueError:
        return radar_ts


def format_friendly_message(
    should_alert: bool,
    decision_reason: str,
    radar_ts: str,
    wind: Dict[str, Any],
    forecast: Dict[str, Any],
    wet_gauges: List[Dict[str, Any]],
    radar: Dict[str, Any],
    laundry_out: bool,
    escalation_note: str = "",
    include_legend: bool = False,
) -> str:
    inner = radar["inner"]
    outer = radar["outer"]
    has_watch_signals = (
        inner["pixels"] > 0
        or outer["pixels"] > 0
        or bool(wet_gauges)
        or bool(forecast.get("wet"))
    )

    # 1. Clear 1-glance verdict banner
    if should_alert:
        verdict = "🔴 BRING IN CLOTHES NOW"
        if escalation_note:
            verdict += f" ({escalation_note})"
        action_line = decision_reason
    elif has_watch_signals:
        verdict = "🟡 HEADS UP — KEEP AN EYE OUT"
        hints = []
        if inner["pixels"] > 0:
            hints.append(f"faint rain ~{inner['closest_km']} km away (confirming)")
        elif outer["pixels"] > 0:
            hints.append(f"{LEVEL_NAMES[outer['max_level']].lower()} rain ~{outer['closest_km']} km upwind (not moving closer yet)")
        if forecast.get("wet"):
            hints.append(f"2h forecast is {forecast['forecast']}")
        elif wet_gauges:
            hints.append(f"light rain at {wet_gauges[0]['name']} ({wet_gauges[0]['dist_km']} km)")
        action_line = "Safe for now, but " + " and ".join(hints) + "."
        if laundry_out:
            action_line += " I'll alert you if it moves closer."
    else:
        verdict = "🟢 ALL CLEAR — SAFE FOR LAUNDRY"
        action_line = "No rain detected within 10 km and the next 2 hours look dry."

    # 2. Compact human-readable supporting facts
    if inner["pixels"] > 0:
        dist_txt = "right overhead" if (inner["closest_km"] is not None and inner["closest_km"] <= 0.5) else f"~{inner['closest_km']} km away"
        radar_line = f"• Radar: {LEVEL_NAMES[inner['max_level']]} rain {dist_txt}"
    elif outer["pixels"] > 0:
        radar_line = f"• Radar: {LEVEL_NAMES[outer['max_level']]} rain ~{outer['closest_km']} km upwind"
    else:
        radar_line = "• Radar: Clear within 10 km"

    if wet_gauges:
        top_g = wet_gauges[0]
        extra_g = f" (+{len(wet_gauges) - 1} more)" if len(wet_gauges) > 1 else ""
        gauge_line = f"• Ground sensors: Wet at {top_g['name']} ({top_g['dist_km']} km, {top_g['mm']} mm){extra_g}"
    else:
        gauge_line = "• Ground sensors: All dry (0 mm nearby)"

    wind_dir = compass_label(wind["dir_deg"])
    wind_txt = f" | Wind from {wind_dir}" if wind_dir != "N/A" else ""
    fc_line = f"• Next 2 hrs: {forecast['forecast']}{wind_txt}"

    footer = f"Updated {_format_radar_time(radar_ts)} SGT"
    if not laundry_out:
        footer += " • Alerts OFF (send /out to monitor)"

    lines = [verdict, action_line, "", radar_line, gauge_line, fc_line]
    if include_legend:
        lines.append("Map: + Home | Orange 4.5 km | Blue 10 km | Red = upwind")
    lines.append(footer)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Poll Cycle
# ---------------------------------------------------------------------------
def run_once(test_mode: bool = False) -> None:
    now = datetime.now(SGT)
    store = StateStore()
    state = store.load() if not test_mode else default_state()

    want_check = False
    if not test_mode:
        want_check = poll_telegram_commands(state, now)

    if not test_mode and state.get("laundry_out") and state.get("laundry_expires_at"):
        expires_at = datetime.fromisoformat(state["laundry_expires_at"])
        if now >= expires_at:
            state["laundry_out"] = False
            state["laundry_expires_at"] = None
            state["prev_frame"] = None
            tg_send_text("⏰ Laundry Mode auto-paused after 8 hours. Send /out if clothes are still outside.")

    if not test_mode and not state.get("laundry_out") and not want_check:
        changed = store.save_if_changed(state)
        print(f"[{now.strftime('%H:%M:%S SGT')}] Idle (Laundry OFF). State saved={changed}")
        return

    wind = fetch_wind()
    time.sleep(0.3)
    forecast = fetch_2h_forecast("Jurong West")
    time.sleep(0.3)
    wet_gauges = fetch_wet_gauges(wind["dir_deg"])
    time.sleep(0.3)
    radar_img, radar_ts, bounds = fetch_70km_radar()
    radar = analyze_radar(radar_img, bounds, wind["dir_deg"])

    should_alert, reason, max_lvl, closest_km = evaluate_alert(
        radar, wet_gauges, forecast, state.get("prev_frame")
    )

    if test_mode:
        print(
            format_friendly_message(
                should_alert=should_alert,
                decision_reason=reason,
                radar_ts=radar_ts,
                wind=wind,
                forecast=forecast,
                wet_gauges=wet_gauges,
                radar=radar,
                laundry_out=True,
                include_legend=True,
            )
        )
        return

    snapshot_bytes: Optional[bytes] = None
    if want_check:
        snapshot_bytes = render_radar_snapshot(radar_img, bounds, wind["dir_deg"])
        caption = format_friendly_message(
            should_alert=should_alert,
            decision_reason=reason,
            radar_ts=radar_ts,
            wind=wind,
            forecast=forecast,
            wet_gauges=wet_gauges,
            radar=radar,
            laundry_out=bool(state.get("laundry_out")),
            include_legend=True,
        )
        tg_send_photo(snapshot_bytes, caption)

    if state.get("laundry_out") and should_alert:
        can_send, cd_note = check_smart_cooldown(state, now, max_lvl, closest_km)
        if can_send:
            if snapshot_bytes is None:
                snapshot_bytes = render_radar_snapshot(radar_img, bounds, wind["dir_deg"])
            caption = format_friendly_message(
                should_alert=True,
                decision_reason=reason,
                radar_ts=radar_ts,
                wind=wind,
                forecast=forecast,
                wet_gauges=wet_gauges,
                radar=radar,
                laundry_out=True,
                escalation_note=cd_note,
                include_legend=False,
            )
            tg_send_photo(snapshot_bytes, caption)
            state["last_alert_at"] = now.isoformat(timespec="seconds")
            state["last_alert_level"] = max_lvl
            state["last_alert_closest_km"] = closest_km
        else:
            print(f"[{now.strftime('%H:%M:%S SGT')}] Alert skipped: {cd_note}")

    state["prev_frame"] = {
        "timestamp": radar_ts,
        "inner_pixels": radar["inner"]["pixels"],
        "outer_pixels": radar["outer"]["pixels"],
        "outer_closest_km": radar["outer"]["closest_km"],
    }
    state["last_poll_at"] = now.isoformat(timespec="seconds")
    changed = store.save_if_changed(state)
    print(f"[{now.strftime('%H:%M:%S SGT')}] Poll complete. alert={should_alert}, saved={changed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jurong West Laundry Rain-Alert Bot (Cloud)")
    parser.add_argument("--once", action="store_true", help="Run a single polling cycle (default)")
    parser.add_argument("--test", action="store_true", help="Dry run: print live NEA diagnostics without Telegram/state writes")
    args = parser.parse_args()
    run_once(test_mode=args.test)


if __name__ == "__main__":
    main()
