"""Local live magnetometer dashboard backed by MagPy and an optional SSH copy.

Run with ``python -m magie.live_magpy_display --help``. The HTTP server is intended
for a trusted local workstation, not for exposure to the public internet.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
import errno
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
import math
import os
import re
import secrets
import shlex
import shutil
import stat
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Protocol, TypedDict, runtime_checkable
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from matplotlib.dates import num2date

from magie.utils import enforce_types

__all__ = [
    "SampleStream", "DisplaySample", "KInterval", "make_samples", "corrected_copy",
    "Monitor", "calculate_live_k", "run_k_monitor", "run_live_display", "main",
]

ASSETS = Path(__file__).parent / "assets" / "live_dashboard"

_PATH_TYPES = (str, os.PathLike)
_NUMBER_TYPES = (int, float, np.integer, np.floating)


@enforce_types(source=str, day=str, layout=str)
def archive_directory(source: str, day: str, layout: str = "{year}/{month}/{day}/iaga2002") -> str:
    """Build an archive directory from a UTC date and a relative date template."""
    date = datetime.strptime(day, "%Y-%m-%d")
    try:
        relative = layout.format(year=date.strftime('%Y'), month=date.strftime('%m'),
                                 day=date.strftime('%d'), date=date.strftime('%Y-%m-%d'),
                                 date_compact=date.strftime('%Y%m%d'))
    except (KeyError, ValueError, IndexError, AttributeError) as exc:
        raise ValueError(f"Invalid archive layout: {exc}") from exc
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not relative.strip():
        raise ValueError("Archive layout must be a non-empty relative path without '..'")
    return source.rstrip('/') + '/' + relative.strip('/')


@enforce_types(source=str, remote=bool, layout=str)
def archive_instruments(source: str, remote: bool, layout: str = "{year}/{month}/{day}/iaga2002") -> dict[str, tuple[str, str]]:
    """Find distinct IAGA archive filename patterns from the last seven UTC days.

    Returns a mapping of filename-derived IDs to display labels and filename
    templates. Missing directories are ignored. Only exact daily IAGA names
    are accepted; cleaned variants and unrelated files are not included.
    """
    now = datetime.now(timezone.utc).date()
    dates = [now - timedelta(days=i) for i in range(7)]
    folders = [archive_directory(source, day.isoformat(), layout) for day in dates]
    if remote:
        host, root = source.split(':', 1)
        paths = [folder.split(':', 1)[1] for folder in folders]
        command = 'find ' + ' '.join(shlex.quote(path) for path in paths) + ' -maxdepth 1 -type f -print 2>/dev/null'
        result = subprocess.run(['ssh', '-oBatchMode=yes', '-oConnectTimeout=10', host, command],
                                capture_output=True, text=True, timeout=30, check=False)
        if result.returncode == 255:
            raise RuntimeError(result.stderr.strip() or 'SSH archive discovery failed')
        names = [Path(line).name for line in result.stdout.splitlines()]
    else:
        names = [path.name for folder in folders for path in Path(folder).glob('*') if path.is_file()]
    found = {}
    pattern = re.compile(r'^([A-Za-z0-9_-]+?)(\d{8})([a-z])((?:sec|min))\.\4$', re.IGNORECASE)
    for name in sorted(names):
        match = pattern.fullmatch(name)
        if not match:
            continue
        prefix, _, quality, cadence = match.groups()
        identifier = f'{prefix.lower()}_{quality.lower()}{cadence.lower()}'
        label = f'{prefix.upper().replace("_", " ")} ({quality.lower()}{cadence.lower()})'
        filename = f'{prefix}{{date_compact}}{quality}{cadence}.{cadence}'
        found[identifier] = (label, filename)
    return found


@enforce_types(path=_PATH_TYPES)
def read_binary_config(path: str | os.PathLike[str]) -> list[dict]:
    """Read and validate named binary sources from an editable TOML file.

    Each ``[[binary]]`` requires a unique id, name and source. Optional fields
    are filename, remote, k_site, correct_xyz and scale. The complete file is
    validated before callers apply any changes.
    """
    with open(path, 'rb') as file:
        document = tomllib.load(file)
    entries = document.get('binary', [])
    if not isinstance(entries, list):
        raise ValueError('binary must be an array of tables')
    result = []
    seen = set()
    allowed = {'id', 'name', 'source', 'filename', 'remote', 'k_site', 'correct_xyz', 'scale'}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - allowed:
            raise ValueError('Each binary entry must be a table with recognised fields')
        for key in ('id', 'name', 'source'):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise ValueError(f'Each binary entry needs a non-empty {key}')
        identifier = entry['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', identifier) or identifier in seen:
            raise ValueError(f'Invalid or duplicate binary id: {identifier}')
        seen.add(identifier)
        for key in ('filename', 'k_site'):
            if key in entry and (not isinstance(entry[key], str) or not entry[key].strip()):
                raise ValueError(f'{key} must be a non-empty string')
        for key in ('remote', 'correct_xyz'):
            if key in entry and not isinstance(entry[key], bool):
                raise ValueError(f'{key} must be true or false')
        scale = entry.get('scale', 1)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError('Binary scale must be a positive finite number')
        result.append(dict(entry))
    return result




@enforce_types(port=int)
def _control_path(port: int) -> Path:
    """Return a private, per-user path for an instance's shutdown credential."""
    directory = Path(tempfile.gettempdir()) / f"magie-live-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Dashboard control directory is not private")
    return directory / f"{port}.token"


@enforce_types(port=int)
def _existing_display(port: int) -> bool:
    """Identify a dashboard, including versions without replacement support."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/", timeout=2) as response:
            page = response.read(512 * 1024)
        return b'Magnetic field, live.' in page and b'expandCompass' in page and b'/api/data' in page
    except (OSError, ValueError, URLError, AttributeError):
        return False


@enforce_types(port=int)
def _stop_existing_display(port: int) -> bool:
    """Request shutdown using the existing same-user instance's credential."""
    try:
        path = _control_path(port)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        with os.fdopen(fd, "r", encoding="ascii") as token_file:
            info = os.fstat(token_file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                return False
            token = token_file.read(256).strip()
        request = Request(f"http://127.0.0.1:{port}/api/shutdown", method="POST",
                          headers={"X-Magie-Control": token})
        with urlopen(request, timeout=3) as response:
            return response.status == 200
    except (OSError, ValueError, URLError, AttributeError):
        return False


@runtime_checkable
class SampleStream(Protocol):
    """Minimal MagPy column access required by :func:`make_samples`."""

    def _get_column(self, key: str) -> Sequence[object] | np.ndarray:
        """Return the values in a MagPy column."""
        ...


class DisplaySample(TypedDict):
    """One UTC observation, with magnetic components in nT and D in degrees."""

    time: str
    x: float | None
    y: float | None
    z: float | None
    h: float | None
    d: float | None
    temperature: float | None
    temperature2: float | None
    latitude: float | None
    longitude: float | None


class KInterval(TypedDict):
    """One UTC three-hour FMI interval and its sample coverage fraction."""

    start: str
    end: str
    value: int | None
    in_progress: bool
    coverage: float


@enforce_types(stream=SampleStream, scale=_NUMBER_TYPES, temperature_key=str, limit=int)


def make_samples(stream: SampleStream, scale: float, temperature_key: str, limit: int) -> list[DisplaySample]:
    """
    Convert MagPy columns to timestamp-sorted dashboard observations.

    Parameters
    ----------
    stream : SampleStream
        MagPy stream providing ``time``, ``x``, ``y``, ``z``, the selected
        temperature column, ``t2``, ``var3`` and ``var4`` through
        ``_get_column``. Numeric MagPy times are Matplotlib date numbers;
        datetime-like values are interpreted as UTC.
    scale : int or float
        Positive multiplier applied to X, Y and Z; results are in nT.
    temperature_key : str
        MagPy column for the first temperature in degrees Celsius. The second
        temperature is ``t2``; ``var3`` and ``var4`` are latitude and longitude
        in degrees for the LEMI files supported by this display.
    limit : int
        Maximum number of recent samples to return; must be positive.

    Returns
    -------
    list of DisplaySample
        Observations sorted by UTC ISO timestamp. Invalid timestamps are
        skipped; missing or invalid measurements are represented by None.
        H is hypot(X, Y) in nT and D is atan2(Y, X) in degrees; D is None
        when H is zero. Geographic interpretation requires geographic axes.

    Raises
    ------
    TypeError
        An argument has an unsupported type.
    ValueError
        The scale or limit is not positive, or the temperature key is empty.

    Notes
    -----
    The input stream is not modified. This function assumes the file's XYZ
    units are nT after any header correction; it does not rotate the sensor.
    """
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not temperature_key.strip():
        raise ValueError("temperature_key must not be empty")
    times = stream._get_column("time")
    keys = ("x", "y", "z", temperature_key, "t2", "var3", "var4")
    columns = {key: stream._get_column(key) for key in set(keys)}
    rows: list[DisplaySample] = []
    for i in range(len(times)):
        try:
            stamp = times[i]
            if isinstance(stamp, (float, int, np.number)):
                dt = num2date(float(stamp), tz=timezone.utc)
            else:
                dt = np.datetime64(stamp, "us").astype(datetime).replace(tzinfo=timezone.utc)
            def optional(key: str) -> float | None:
                """Keep absent or non-finite auxiliary measurements as None."""
                try:
                    value = float(columns[key][i])
                    return value if math.isfinite(value) else None
                except (IndexError, TypeError, ValueError):
                    return None
            x, y, z = (value * scale if value is not None else None
                       for value in (optional(key) for key in ("x", "y", "z")))
            h = math.hypot(x, y) if x is not None and y is not None else None
            rows.append(dict(time=dt.isoformat(), x=x, y=y, z=z, h=h,
                             d=math.degrees(math.atan2(y, x)) if h and x is not None and y is not None else None,
                             temperature=optional(temperature_key),
                             temperature2=optional("t2"), latitude=optional("var3"),
                             longitude=optional("var4")))
        except (IndexError, TypeError, ValueError, OverflowError):
            continue
    rows.sort(key=lambda row: row["time"])
    return rows[-limit:]


@enforce_types(source=_PATH_TYPES, destination=_PATH_TYPES, correct_xyz=bool)
def corrected_copy(source: str | os.PathLike[str], destination: str | os.PathLike[str],
                   correct_xyz: bool = True) -> None:
    """
    Copy a MagPyBin v1.1 file, optionally correcting XYZ header divisors.

    Parameters
    ----------
    source, destination : str or os.PathLike
        Distinct source and output files. The output is overwritten only after
        the source header is validated; its parent directory must already exist.
    correct_xyz : bool, optional
        Set the X, Y and Z header divisors to one when true (the default).
        Other divisors and the binary records are preserved. When false all
        divisors retain their original values.

    Raises
    ------
    TypeError
        An argument has an unsupported type.
    ValueError
        The source and destination resolve to the same file, or the source is
        not a supported MagPyBin v1.1 header with XYZ keys.
    UnicodeDecodeError
        The header is not ASCII.
    OSError
        A file cannot be opened or copied. A copy failure can leave a partial
        destination. The source file is never intentionally modified.

    Notes
    -----
    The dashboard uses a temporary output because it must correct the header
    before MagPy reads a live file; it never rewrites the acquisition file.
    """
    source, destination = Path(source), Path(destination)
    if (source.resolve() == destination.resolve()
            or (destination.exists() and source.exists() and source.samefile(destination))):
        raise ValueError("source and destination must be different files")
    with source.open("rb") as src:
        header = src.readline()
        parts = header.decode("ascii").split()
        if len(parts) != 9 or parts[:2] != ["#", "MagPyBin"]:
            raise ValueError("Expected a MagPyBin v1.1 header with XYZ keys")
        keys = parts[3].strip("[]").split(",")
        divisors = parts[6].strip("[]").split(",")
        if len(keys) != len(divisors) or not all(k in keys for k in ("x", "y", "z")):
            raise ValueError("Invalid MagPyBin XYZ divisor list")
        if correct_xyz:
            for key in ("x", "y", "z"):
                divisors[keys.index(key)] = "1"
        parts[6] = "[" + ",".join(divisors) + "]"
        with destination.open("wb") as dst:
            dst.write((" ".join(parts) + "\n").encode("ascii"))
            shutil.copyfileobj(src, dst)


class Monitor:
    """
    Poll a local or SSH MagPyBin or IAGA-2002 source and retain dashboard state.

    Parameters
    ----------
    source : str or os.PathLike
        Local file/directory or ``host:/absolute/path`` when ``remote`` is true.
        A ``{date}`` token expands to a UTC ``YYYY-MM-DD`` date.
    remote : bool
        Copy the selected remote file through non-interactive ``scp``.
    interval : int or float
        Positive target interval between polling starts in seconds. Polls do
        not overlap; a slow copy or read delays the next poll.
    scale : int or float
        Positive additional multiplier applied to XYZ after MagPy reads them.
    temperature_key : str
        MagPy column used for the first temperature.
    limit : int
        Positive maximum number of observations retained for the display.
    filename : str or None, optional
        Filename inside a source directory, optionally containing ``{date}``.
        Local directories support a glob; SSH expects an exact filename. None
        uses the local directory's lexicographically last ``*.bin`` file, or
        treats the remote source as an explicit file.
    station : str, optional
        Label shown in the dashboard, default ``"LEMI magnetometer"``.
    correct_xyz : bool, optional
        Correct XYZ header divisors to one in a temporary copy, default true.
    k_site : str or None, optional
        Station metadata alias used by the independent K worker. None disables
        K calculation until an alias is provided.
    iaga_archive : bool, optional
        Treat source as an archive root with daily YYYY/MM/DD/iaga2002 folders.
        The filename supports ``{date_compact}`` as YYYYMMDD and defaults to
        the Dunsink LEMI variation filename.
    archive_layout : str, optional
        Relative date template below the archive root, using year, month, day,
        date or date_compact placeholders.

    Attributes
    ----------
    state : dict
        Most recent observations, status, source, refresh time and K results.
        Use ``lock`` when accessing or updating state across threads. Samples
        are UTC; XYZ/H are nT, D and position are degrees, temperatures are °C.
    lock : threading.Lock
        Lock protecting ``state``; file-history caches are managed by the
        polling and K workers.

    Raises
    ------
    TypeError
        An argument has an unsupported type.
    ValueError
        Required text, remote source or filename is invalid, or the interval,
        scale or limit is not positive.

    Notes
    -----
    Construction has no filesystem or network side effects. ``update`` reads
    one snapshot, and ``run`` repeats indefinitely. Dated history is cached
    until it falls outside the rolling window; absent historical files retry
    after 60 seconds. Errors are reported in state without replacing a prior
    successful observation with an empty list. Source files are not modified.
    """

    @enforce_types(source=_PATH_TYPES, remote=bool, interval=_NUMBER_TYPES,
                   scale=_NUMBER_TYPES, temperature_key=str, limit=int,
                   filename=(str, type(None)), station=str, correct_xyz=bool,
                   k_site=(str, type(None)), iaga_archive=bool, archive_layout=str)
    def __init__(self, source: str | os.PathLike[str], remote: bool, interval: float, scale: float,
                 temperature_key: str, limit: int, filename: str | None = None,
                 station: str = "LEMI magnetometer", correct_xyz: bool = True,
                 k_site: str | None = None, iaga_archive: bool = False,
                 archive_layout: str = "{year}/{month}/{day}/iaga2002") -> None:
        source = os.fsdecode(source)
        if not source.strip() or not temperature_key.strip() or not station.strip():
            raise ValueError("source, temperature_key and station must not be empty")
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be finite and positive")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        if limit <= 0:
            raise ValueError("limit must be positive")
        if filename and ("/" in filename or filename in (".", "..")):
            raise ValueError("filename must be a filename or local glob, not a path")
        if remote:
            if source.startswith("-") or ":" not in source or not source.split(":", 1)[1].startswith("/"):
                raise ValueError("remote source must be host:/absolute/path")
            if source.endswith("/") and not filename and not iaga_archive:
                raise ValueError("a remote directory requires filename")
            if filename and any(char in filename for char in "*?[]"):
                raise ValueError("remote filename must be exact, not a glob")
        self.source, self.remote, self.interval = source, remote, interval
        self.scale, self.temperature_key, self.limit = scale, temperature_key, limit
        self.filename, self.correct_xyz = filename, correct_xyz
        self.k_site = k_site
        self.iaga_archive = iaga_archive
        self.archive_layout = archive_layout
        if iaga_archive:
            archive_directory(source, '2000-01-01', archive_layout)
        self.stop_event = threading.Event()
        self.dated = iaga_archive or "{date}" in source or (filename is not None and "{date}" in filename)
        self.history: dict[str, list[DisplaySample]] = {}
        self.history_retry: dict[str, float] = {}
        self.history_lock = threading.Lock()
        self.history_ready = threading.Event()
        self.today_ready = threading.Event()
        self.today_samples: list[DisplaySample] = []
        self.today_date: str | None = None
        self.temperature_labels = ["Temperature 1", "Temperature 2"]
        self.station_from_header = False
        self.lock = threading.Lock()
        self.state = {"samples": [], "error": "Waiting for first update", "updated": None,
                      "scale": scale, "source": source, "interval": interval,
                      "station": station, "correct_xyz": correct_xyz, "history_warnings": [],
                      "source_format": "IAGA-2002" if iaga_archive or source.lower().endswith((".sec", ".min")) or (filename and filename.lower().endswith((".sec", ".min"))) else "MagPyBin",
                      "k": {"values": [], "status": "Waiting for K calculation", "updated": None}}

    @enforce_types(date=str)
    def _read_day(self, date: str) -> list[DisplaySample]:
        """Read a dated source snapshot, correcting only its temporary copy."""
        day = datetime.strptime(date, "%Y-%m-%d")
        from magpy.stream import read
        with tempfile.TemporaryDirectory(prefix="magie-lemi-") as tmp:
            source = self.source.replace("{date}", date)
            filename = self.filename.replace("{date}", date) if self.filename else None
            if self.iaga_archive:
                source = archive_directory(source, date, self.archive_layout) + '/'
                filename = (self.filename or "dun_lemi{date_compact}vsec.sec").replace(
                    "{date_compact}", day.strftime("%Y%m%d")).replace("{date}", date)
            if self.remote:
                if filename:
                    source = source.rstrip("/") + "/" + filename
                path = Path(tmp) / (Path(source).name or "source.bin")
                subprocess.run(["scp", "-q", "-oBatchMode=yes", "-oConnectTimeout=10",
                                source, str(path)], check=True, timeout=60,
                               capture_output=True)
            else:
                path = Path(source)
                if path.is_dir():
                    files = sorted(p for p in path.glob(filename or "*.bin") if p.is_file())
                    if not files:
                        raise ValueError("No matching binary files in local directory")
                    path = files[-1]
            is_iaga = self.iaga_archive or path.suffix.lower() in (".sec", ".min")
            if is_iaga:
                stream = read(str(path), datecheck=False)
                if not str(stream.header.get("DataComponents", "")).upper().startswith("XYZ"):
                    raise ValueError("IAGA-2002 source must contain XYZ components")
                if self.station_from_header and stream.header.get("StationName"):
                    with self.lock:
                        self.state["station"] = str(stream.header["StationName"]) + " (IAGA)"
            else:
                corrected = Path(tmp) / "corrected.bin"
                corrected_copy(path, corrected, self.correct_xyz)
                stream = read(str(corrected), datecheck=False)
            if date == self.today_date:
                labels = [stream.header.get(f"col-{key}", "") for key in (self.temperature_key, "t2")]
                # The physical meanings are inferred from these channel names;
                # the LEMI-018 documentation found does not define TE and TF.
                descriptions = {"TE": "Electronics (TE)", "TF": "Sensor (TF)"}
                self.temperature_labels = [descriptions.get(str(label).upper(), f"Temperature {i + 1}")
                                           for i, label in enumerate(labels)]
            samples = make_samples(stream, self.scale, self.temperature_key, self.limit)
            if is_iaga:
                # IAGA station coordinates are header metadata, not sample columns.
                for key, header_key, bound in (("latitude", "DataAcquisitionLatitude", 90),
                                               ("longitude", "DataAcquisitionLongitude", 180)):
                    try:
                        value = float(stream.header.get(header_key))
                        value = value if math.isfinite(value) and abs(value) <= bound else None
                    except (TypeError, ValueError):
                        value = None
                    for sample in samples:
                        sample[key] = value
        if not samples:
            raise ValueError("No data available in source")
        return samples

    def update(self) -> None:
        """
        Refresh today's data and publish the available rolling history once.

        Notes
        -----
        File, transfer and reader failures are recorded in ``state["error"]``;
        The background history worker records missing dates for retry after
        60 seconds. A failed refresh retains previous samples
        when no samples are available. Network and temporary-file work
        occurs here, never at construction or import.
        """
        now = datetime.now(timezone.utc)
        today = now.date().isoformat()
        if self.today_date != today:
            if self.today_date and self.today_samples:
                with self.history_lock:
                    self.history[self.today_date] = self.today_samples
            self.today_date, self.today_samples = today, []
        error = None
        try:
            self.today_samples = self._read_day(today)
        except Exception as exc:
            error = str(exc)
            if isinstance(exc, subprocess.CalledProcessError):
                error = exc.stderr.decode(errors="replace").strip() or error

        # A rolling 72-hour window can touch four UTC calendar dates.
        days = [(now.date() - timedelta(days=i)).isoformat() for i in range(1, 4)] if self.dated else []
        with self.history_lock:
            history = dict(self.history)
            unavailable = set(self.history_retry)
        warnings = [f"{day}: historical file unavailable" for day in days if day in unavailable]
        if any(day not in history and day not in unavailable for day in days):
            warnings.append("Loading recent history")
        samples = [row for day in reversed(days) for row in history.get(day, [])]
        samples.extend(self.today_samples)
        samples.sort(key=lambda row: row["time"])
        if self.dated:
            cutoff = (now - timedelta(days=3)).isoformat()
            samples = [row for row in samples if row["time"] >= cutoff]
        samples = samples[-self.limit:]
        with self.lock:
            # Keep the previous state when the current snapshot has no samples.
            if samples:
                self.state["samples"] = samples
            self.state.update(error=error, history_warnings=warnings,
                              temperature_labels=self.temperature_labels)
            if error is None:
                self.state["updated"] = now.isoformat()
        self.today_ready.set()

    def load_history(self) -> None:
        """Load recent completed days once, sharing snapshots with the K worker.

        The three-day plot may touch three previous dates; K can additionally
        require a fourth. Missing days are retried after 60 seconds. Network
        and disk reads occur outside the cache lock so live updates continue.
        """
        if not self.dated:
            self.history_ready.set()
            return
        now = datetime.now(timezone.utc)
        count = 4 if self.k_site else 3
        days = [(now.date() - timedelta(days=i)).isoformat() for i in range(1, count + 1)]
        with self.history_lock:
            self.history = {day: rows for day, rows in self.history.items() if day in days}
            self.history_retry = {day: retry for day, retry in self.history_retry.items() if day in days}
        for day in days:
            if self.stop_event.is_set():
                break
            with self.history_lock:
                needed = day not in self.history and time.monotonic() >= self.history_retry.get(day, 0)
            if not needed:
                continue
            try:
                rows = self._read_day(day)
            except Exception:
                with self.history_lock:
                    self.history_retry[day] = time.monotonic() + 60
            else:
                with self.history_lock:
                    self.history[day] = rows
                    self.history_retry.pop(day, None)
        self.history_ready.set()

    def run_history(self) -> None:
        """Maintain the completed-day cache without blocking live polling."""
        while not self.stop_event.is_set():
            self.load_history()
            self.stop_event.wait(10)

    def run(self) -> None:
        """Poll indefinitely at the configured target interval without overlap."""
        while not self.stop_event.is_set():
            started = time.monotonic()
            self.update()
            # Do not overlap copies/reads if they take longer than the interval.
            self.stop_event.wait(max(0, self.interval - (time.monotonic() - started)))

    def stop(self) -> None:
        """Stop background workers after any in-flight file read completes."""
        self.stop_event.set()
        self.today_ready.set()
        self.history_ready.set()

    def fresh_copy(self) -> Monitor:
        """Return the same source configuration without readings or workers."""
        with self.lock:
            station = self.state['station']
        copy = Monitor(self.source, self.remote, self.interval, self.scale,
                       self.temperature_key, self.limit, self.filename, station,
                       self.correct_xyz, self.k_site, self.iaga_archive, self.archive_layout)
        copy.station_from_header = self.station_from_header
        return copy


@enforce_types(monitor=Monitor, start=str, end=str)
def archive_window(monitor: Monitor, start: str, end: str) -> dict:
    """Read up to 31 inclusive UTC archive days for a historical plot.

    One observed sample per UTC minute is retained to keep long plots
    responsive. Missing files are returned as warnings, not fabricated data.
    This does not affect the live monitor or calculate historical K values.
    """
    first = datetime.strptime(start, '%Y-%m-%d').date()
    last = datetime.strptime(end, '%Y-%m-%d').date()
    if first > last or (last - first).days >= 31:
        raise ValueError('Choose an inclusive date range of at most 31 days')
    if not monitor.dated:
        raise ValueError('Date selection requires a daily archive or dated source')
    samples = []
    missing = []
    for offset in range((last - first).days + 1):
        day = (first + timedelta(days=offset)).isoformat()
        try:
            rows = monitor._read_day(day)
        except Exception:
            missing.append(day)
            continue
        previous_minute = None
        for row in rows:
            minute = row['time'][:16]
            if minute != previous_minute:
                samples.append(row)
                previous_minute = minute
    return {'samples': samples, 'missing': missing, 'start': start, 'end': end}


@enforce_types(samples=list, site=str, now=datetime)
def calculate_live_k(samples: list[DisplaySample], site: str, now: datetime) -> list[KInterval]:
    """
    Calculate provisional live FMI K from LEMI observations.

    Parameters
    ----------
    samples : list of dict
        ISO timestamp strings under ``time`` and numeric XYZ values in nT or
        None for missing components under ``x``, ``y`` and ``z``. Naive timestamps are interpreted as UTC; aware times
        are converted to UTC. Native cadence is one second or one minute.
        Missing timestamps are placed on a regular grid as NaNs; duplicate
        timestamps keep the last observation. The input list is not modified.
    site : str
        MAGIE station alias with numeric K9 threshold and longitude metadata.
    now : datetime.datetime
        Timezone-aware acquisition cutoff; converted to UTC. Observations after
        this time are excluded and missing future values are padded with NaNs.

    Returns
    -------
    list of KInterval
        UTC three-hour intervals in the previous three days. ``value`` is an
        integer 0–9 or None, ``coverage`` is the observed fraction and
        ``in_progress`` identifies the interval containing the cutoff.

    Raises
    ------
    TypeError
        An argument or sample field has an unsupported type.
    ValueError
        Samples, cadence, timezone, coverage or station metadata are invalid,
        or there is not enough recent history for the live calculation.

    Notes
    -----
    This applies MagPy's live filter and FMI method with the station's K9 and
    longitude; it does not rotate axes or run experimental anomaly removal.
    At least 45 hours and 80% horizontal coverage are required. Individual
    intervals need 80% coverage, and the current interval needs 30 minutes of
    observations. FMI may still return None. All results are provisional.
    """
    if not site.strip():
        raise ValueError("site must not be empty")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    for sample in samples:
        if not isinstance(sample, dict):
            raise TypeError("each sample must be a dictionary")
        if not isinstance(sample.get("time"), str):
            raise TypeError("each sample time must be a UTC ISO timestamp string")
        for key in ("x", "y", "z"):
            if key not in sample or (sample[key] is not None and not isinstance(sample[key], _NUMBER_TYPES)):
                raise TypeError(f"each sample {key} must be numeric or None")
    from magpy.core import activity
    from magpy.stream import DataStream, join_streams
    from magie.k_index_magpy import _empty_padding_stream
    from magie.utils import get_site_metadata

    metadata = get_site_metadata(site)
    if not metadata or not isinstance(metadata.get("k9_threshold"), (int, float)):
        raise ValueError(f"No numeric K9 threshold and location for {site!r}")
    if not samples:
        raise ValueError("No LEMI samples available")
    frame = pd.DataFrame(samples, columns=["time", "x", "y", "z"])
    frame["time"] = pd.to_datetime(frame["time"], utc=True).dt.tz_localize(None)
    cutoff = pd.Timestamp(now).tz_convert("UTC").tz_localize(None).floor("s")
    frame = frame[frame.time <= cutoff].drop_duplicates("time", keep="last").set_index("time").sort_index()
    if frame.empty:
        raise ValueError("No observations before the live cutoff")
    deltas = frame.index.to_series().diff().dt.total_seconds().dropna()
    cadence = float(deltas.median()) if len(deltas) else 0
    if cadence not in (1, 60):
        raise ValueError("K calculation requires a regular 1-second or 1-minute cadence")
    step = int(cadence)
    start = cutoff.floor("D") - pd.Timedelta(days=4)
    frame = frame.loc[start:cutoff]
    if frame.empty or frame.index[-1] < cutoff - pd.Timedelta(minutes=2):
        raise ValueError("Latest LEMI sample is delayed; K is unavailable")
    if frame.index[0] > cutoff - pd.Timedelta(hours=45):
        raise ValueError("At least 45 hours of preceding data are needed for live FMI K")
    if any(frame.index.second % step) or any(frame.index.microsecond):
        raise ValueError("K input timestamps must align to their cadence")
    grid = pd.date_range(start, cutoff.floor(f"{step}s"), freq=f"{step}s")
    frame = frame.reindex(grid)
    for key in ("x", "y", "z"):
        frame[key] = pd.to_numeric(frame[key], errors="coerce").replace([99999, 999999, 99999.99], np.nan)
    valid = frame[["x", "y"]].notna().all(axis=1)
    if valid.loc[cutoff - pd.Timedelta(hours=45):cutoff].mean() < .8:
        raise ValueError("Less than 80% coverage in the 45-hour FMI history")
    arr = [np.asarray([]) for _ in DataStream().KEYLIST]
    arr[0] = grid.to_numpy(dtype="datetime64[us]").astype(object)
    for key in ("x", "y", "z"):
        arr[DataStream().KEYLIST.index(key)] = frame[key].to_numpy(dtype=float)
    stream = DataStream(header={"DataSamplingRate": cadence, "col-x": "X", "col-y": "Y", "col-z": "Z"},
                        ndarray=np.asarray(arr, dtype=object))
    # Match operational live_k: pad unobserved future with NaNs, then filter
    # before the FMI calculation. Never introduce future magnetic values.
    stream = join_streams(stream, _empty_padding_stream(cutoff + pd.Timedelta(seconds=step), site,
                                                        sampling_step_seconds=step))
    stream = stream.filter()
    result = activity.K_fmi(stream, K9_limit=metadata["k9_threshold"],
                            longitude=metadata["geodetic_longitude"], step_size=60)
    values: list[KInterval] = []
    for stamp, value in zip(result["time"], result["var1"]):
        middle = pd.Timestamp(stamp)
        if middle.tzinfo is not None:
            middle = middle.tz_convert("UTC").tz_localize(None)
        begin = middle.floor("3h")
        if begin > cutoff or begin < cutoff - pd.Timedelta(days=3):
            continue
        finish = begin + pd.Timedelta(hours=3)
        observed_end = min(finish, cutoff + pd.Timedelta(seconds=step))
        expected = max(1, int((observed_end - begin).total_seconds() / step))
        count = int(valid.loc[(valid.index >= begin) & (valid.index < observed_end)].sum())
        elapsed = (observed_end - begin).total_seconds()
        good = count / expected >= .8 and (finish <= cutoff or elapsed >= 1800)
        value = float(value)
        values.append({"start": begin.isoformat() + "+00:00", "end": finish.isoformat() + "+00:00",
                       "value": int(value) if good and np.isfinite(value) and 0 <= value <= 9 else None,
                       "in_progress": bool(finish > cutoff), "coverage": round(min(1, count / expected), 3)})
    return values


@enforce_types(monitor=Monitor, semaphore=(threading.Semaphore, type(None)))
def run_k_monitor(monitor: Monitor, semaphore: threading.Semaphore | None = None) -> None:
    """
    Refresh live FMI K in a worker using the shared completed-day cache.

    Parameters
    ----------
    monitor : Monitor
        Source and shared state. This function runs indefinitely, refreshing
        approximately once per minute without delaying the main polling loop.
    semaphore : threading.Semaphore or None, optional
        Shared limit on concurrent K calculations. None applies no shared limit.

    Raises
    ------
    TypeError
        ``monitor`` is not a Monitor.

    Notes
    -----
    Results and recoverable errors are published to ``monitor.state["k"]``
    under its lock. Dated sources may require four previous UTC days of files;
    the separate history worker loads and retries those files.
    """
    monitor.today_ready.wait()
    if monitor.dated:
        monitor.history_ready.wait()
    while not monitor.stop_event.is_set():
        started = time.monotonic()
        now = datetime.now(timezone.utc)
        if semaphore is not None and not semaphore.acquire(blocking=False):
            monitor.stop_event.wait(5)
            continue
        try:
            if not monitor.k_site:
                raise ValueError("Set --k-site to a station with K9 metadata to enable K")
            today = now.date().isoformat()
            with monitor.lock:
                samples = list(monitor.state["samples"])
            if monitor.dated:
                # K's operational live workflow needs four preceding UTC days;
                # keep these outside the dashboard's rolling three-day window.
                days = [(now.date() - timedelta(days=i)).isoformat() for i in range(1, 5)]
                with monitor.history_lock:
                    known = dict(monitor.history)
                samples = [row for day in reversed(days) for row in known.get(day, [])] + [
                    row for row in samples if row["time"][:10] == today]
            # Missing components are converted to NaN by the calculation;
            # retain the shared rows instead of copying every sample dictionary.
            values = calculate_live_k(samples, monitor.k_site, now)
            if not values or not any(row["value"] is not None for row in values):
                raise ValueError("Not enough valid observations to calculate K")
            result = {"values": values, "status": None, "updated": now.isoformat(), "site": monitor.k_site}
        except Exception as exc:
            result = {"values": [], "status": str(exc), "updated": now.isoformat(), "site": monitor.k_site}
        finally:
            if semaphore is not None:
                semaphore.release()
        with monitor.lock:
            monitor.state["k"] = result
        monitor.stop_event.wait(max(1, 60 - (time.monotonic() - started)))


@enforce_types(argv=(list, type(None)))
def main(argv: list[str] | None = None) -> None:
    """
    Parse CLI options and serve the dashboard on localhost until interrupted.

    Notes
    -----
    The HTTP server is intended for a trusted local workstation. Invalid CLI
    arguments exit through argparse. When a port is occupied, an interactive
    terminal can start a second display, replace a supported same-user display,
    or leave it running. See ``--help`` for options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="Local path, or SSH source with --remote (legacy syntax)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local", help="Local file or directory")
    group.add_argument("--ssh", help="SSH source as host:/absolute/file or host:/absolute/directory/ with --filename")
    parser.add_argument("--remote", action="store_true", help="Treat the positional source as an SSH source")
    parser.add_argument("--filename", help="Filename for an SSH directory, or glob for a local directory; {date} means current UTC date")
    parser.add_argument("--iaga-archive", action="store_true", help="Read YYYY/MM/DD/iaga2002 files; defaults to dun_lemi{date_compact}vsec.sec")
    parser.add_argument("--archive-layout", default="{year}/{month}/{day}/iaga2002", help="Relative archive date template")
    parser.add_argument("--binary-config", help="TOML file of binary sources; reload with the dashboard button")
    parser.add_argument("--auto-stations", action="store_true", help="Discover archive stations without a preselected instrument")
    lemi_group = parser.add_mutually_exclusive_group()
    lemi_group.add_argument("--lemi-ssh", help="Optional SSH directory or dated file for a separate live LEMI binary tab")
    lemi_group.add_argument("--lemi-local", help="Optional local directory or dated file for a separate live LEMI binary tab")
    parser.add_argument("--lemi-filename", default="LEMI018_3_0001_{date}.bin", help="LEMI binary filename template for a directory source")
    parser.add_argument("--binary-local", action="append", nargs=3, default=[], metavar=("NAME", "PATH", "FILENAME"), help="Add a named local binary tab; use - as filename for a file path; repeatable")
    parser.add_argument("--binary-ssh", action="append", nargs=3, default=[], metavar=("NAME", "HOST:/PATH", "FILENAME"), help="Add a named SSH binary tab; use - as filename for a file path; repeatable")
    parser.add_argument("--discovery-interval", type=int, default=60, help="Deprecated; instrument scans now run on request")
    parser.add_argument("--station", default="LEMI magnetometer", help="Station name displayed on the page")
    parser.add_argument("--k-site", help="Station metadata alias for live FMI K (defaults to --station when recognised)")
    parser.add_argument("--preserve-xyz-divisors", action="store_true", help="Use the XYZ divisors recorded in the file header")
    parser.add_argument("--interval", type=float, default=1, help="Target refresh interval in seconds (default: 1)")
    parser.add_argument("--xyz-scale", type=float, default=1, help="Additional multiplier applied after reading (default: 1)")
    parser.add_argument("--temperature-key", default="t1", help="MagPy temperature column (default: t1)")
    parser.add_argument("--limit", type=int, default=259200, help="Maximum recent samples shown (default: 259200)")
    parser.add_argument("--max-active", type=int, default=None, help="Optional maximum concurrent active instruments (default: no limit)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.source and (args.local or args.ssh):
        parser.error("use either a positional source or --local/--ssh")
    if args.remote and (not args.source or args.local or args.ssh):
        parser.error("--remote requires a positional source; use --ssh instead")
    source = args.ssh or args.local or args.source
    remote = bool(args.ssh or args.remote)
    if not source:
        parser.error("provide --local PATH or --ssh HOST:/PATH")
    if args.auto_stations and not args.iaga_archive:
        parser.error("--auto-stations requires --iaga-archive")
    if (not math.isfinite(args.interval) or args.interval <= 0 or args.limit <= 0
            or not math.isfinite(args.xyz_scale) or args.xyz_scale <= 0):
        parser.error("interval, limit and xyz-scale must be positive")
    if args.discovery_interval < 1:
        parser.error("discovery-interval must be positive")
    if args.max_active is not None and args.max_active < 1:
        parser.error("max-active must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.filename and ("/" in args.filename or args.filename in (".", "..")):
        parser.error("--filename must be a filename or local glob, not a path")
    if remote:
        if source.startswith("-") or ":" not in source or not source.split(":", 1)[1].startswith("/"):
            parser.error("SSH source must be host:/absolute/path")
        if source.endswith("/") and not args.filename and not args.iaga_archive:
            parser.error("an SSH directory requires --filename")
        if args.filename and any(char in args.filename for char in "*?[]"):
            parser.error("--filename must be an exact filename for SSH sources")
    elif args.filename and not args.iaga_archive and not Path(source.replace("{date}", "2000-01-01")).is_dir():
        parser.error("--filename requires a local directory")
    from magie.utils import get_site_metadata
    k_site = args.k_site or (args.station if get_site_metadata(args.station) else None)
    if args.k_site and not get_site_metadata(args.k_site):
        parser.error("--k-site is not a recognised station alias")
    try:
        _serve_display(source=source, remote=remote, interval=args.interval, xyz_scale=args.xyz_scale,
                       temperature_key=args.temperature_key, limit=args.limit, filename=args.filename,
                       station=args.station, preserve_xyz_divisors=args.preserve_xyz_divisors, k_site=k_site,
                       iaga_archive=args.iaga_archive, archive_layout=args.archive_layout,
                       binary_config=args.binary_config, auto_stations=args.auto_stations, port=args.port,
                       lemi_ssh=args.lemi_ssh, lemi_local=args.lemi_local, lemi_filename=args.lemi_filename,
                       binary_local=args.binary_local, binary_ssh=args.binary_ssh, max_active=args.max_active)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            parser.exit(1, f'{exc}\n')
        raise


def _serve_display(source: str, remote: bool, interval: float, xyz_scale: float,
                   temperature_key: str, limit: int, filename: str | None, station: str,
                   preserve_xyz_divisors: bool, k_site: str | None, iaga_archive: bool,
                   archive_layout: str, binary_config: str | None, auto_stations: bool,
                   port: int, lemi_ssh: str | None, lemi_local: str | None,
                   lemi_filename: str, binary_local: list, binary_ssh: list,
                   idle_timeout: float = 300, max_active: int | None = None) -> None:
    """Serve configured monitors until interrupted; used by both public interfaces."""
    from magie.utils import get_site_metadata
    monitor = Monitor(source, remote, interval, xyz_scale, temperature_key,
                      limit, filename, station, not preserve_xyz_divisors, k_site,
                      iaga_archive, archive_layout)
    control_token = secrets.token_urlsafe(32)
    monitors = {} if auto_stations else {'main': monitor}
    monitor_lock = threading.Lock()
    running = set()
    last_access: dict[str, float] = {}
    history_requests: dict[Monitor, int] = {}
    archive_slot = threading.BoundedSemaphore(1)
    k_slot = threading.BoundedSemaphore(1)
    data_slots = threading.BoundedSemaphore(2)
    shutdown_event = threading.Event()

    def retire_idle_locked(now: float) -> None:
        """Stop idle workers and replace them with empty source configurations."""
        for identifier in list(running):
            item = monitors.get(identifier)
            if item is None or history_requests.get(item, 0):
                continue
            if now - last_access.get(identifier, now) < idle_timeout:
                continue
            monitors[identifier] = item.fresh_copy()
            running.remove(identifier)
            last_access.pop(identifier, None)
            item.stop()

    def activate(identifier: str, *, pin: bool = False) -> Monitor | None:
        """Start or touch an instrument; optionally protect an archive request."""
        with monitor_lock:
            now = time.monotonic()
            retire_idle_locked(now)
            item = monitors.get(identifier)
            if item is not None and identifier not in running:
                if max_active is not None and len(running) >= max_active:
                    raise RuntimeError('Dashboard is at instrument capacity; try again after another instrument is idle')
                running.add(identifier)
                threading.Thread(target=item.run, daemon=True).start()
                threading.Thread(target=item.run_history, daemon=True).start()
                threading.Thread(target=run_k_monitor, args=(item, k_slot), daemon=True).start()
            if item is not None:
                last_access[identifier] = now
                if pin:
                    history_requests[item] = history_requests.get(item, 0) + 1
            return item

    def release_history(identifier: str, item: Monitor) -> None:
        """Release an archive request and record its last completed access."""
        with monitor_lock:
            remaining = history_requests.get(item, 0) - 1
            if remaining > 0:
                history_requests[item] = remaining
            else:
                history_requests.pop(item, None)
            if monitors.get(identifier) is item:
                last_access[identifier] = time.monotonic()

    def reap_idle() -> None:
        """Periodically release unused instruments without touching active views."""
        while not shutdown_event.wait(min(30, max(1, idle_timeout / 2))):
            with monitor_lock:
                retire_idle_locked(time.monotonic())

    lemi_source = lemi_ssh or lemi_local
    if lemi_source:
        lemi_filename = lemi_filename if lemi_source.endswith('/') or (lemi_local and Path(lemi_source).is_dir()) else None
        try:
            monitors['lemi_binary'] = Monitor(lemi_source, bool(lemi_ssh), interval,
                xyz_scale, temperature_key, limit, lemi_filename,
                'Dunsink LEMI (binary)', not preserve_xyz_divisors, 'dun_lemi')
        except ValueError as exc:
            raise ValueError(str(exc)) from exc

    binary_sources = [(False, values) for values in binary_local] + [(True, values) for values in binary_ssh]
    for index, (is_remote, values) in enumerate(binary_sources):
        name, binary_path, binary_filename = values
        binary_file = None if binary_filename == '-' else binary_filename
        if not is_remote and binary_file and not Path(binary_path).is_dir():
            raise ValueError(f"binary source {name!r}: filename requires a local directory")
        try:
            monitors[f'binary_{index}'] = Monitor(binary_path, is_remote, interval,
                xyz_scale, temperature_key, limit, binary_file, f'{name} (binary)',
                not preserve_xyz_divisors, name if get_site_metadata(name) else None)
        except ValueError as exc:
            raise ValueError(f"binary source {name!r}: {exc}") from exc

    configured_signatures: dict[str, str] = {}

    def reload_binary_sources() -> None:
        """Apply a complete valid configuration while retaining unchanged workers."""
        if not binary_config:
            return
        entries = read_binary_config(binary_config)
        candidates = {}
        for entry in entries:
            identifier = 'config_' + entry['id']
            alias = entry.get('k_site') or (entry['name'] if get_site_metadata(entry['name']) else None)
            if alias and not get_site_metadata(alias):
                raise ValueError(f"Unknown K site {alias!r} for {entry['name']!r}")
            item = Monitor(entry['source'], entry.get('remote', False), interval,
                           entry.get('scale', 1), temperature_key, limit,
                           entry.get('filename'), entry['name'] + ' (binary)',
                           entry.get('correct_xyz', False), alias)
            candidates[identifier] = (json.dumps(entry, sort_keys=True), item)
        stopped = []
        with monitor_lock:
            for identifier in set(configured_signatures) - set(candidates):
                stopped.append(monitors.pop(identifier))
                configured_signatures.pop(identifier)
                running.discard(identifier)
                last_access.pop(identifier, None)
            for identifier, (signature, item) in candidates.items():
                if configured_signatures.get(identifier) == signature:
                    continue
                if identifier in monitors:
                    stopped.append(monitors[identifier])
                    running.discard(identifier)
                    last_access.pop(identifier, None)
                monitors[identifier] = item
                configured_signatures[identifier] = signature
        for item in stopped:
            item.stop()

    def discover() -> str | None:
        """Discover recent instruments and include known Valentia/FLO tabs."""
        if not iaga_archive:
            return None
        error = None
        try:
            instruments = archive_instruments(source, remote, archive_layout)
        except Exception as exc:
            print(f'Could not discover archive instruments: {exc}', file=sys.stderr, flush=True)
            error = str(exc)
            instruments = {}
        # Keep these stations selectable even when their latest files are delayed.
        # A recently discovered filename takes precedence over the fallback.
        prefixes = {filename.split('{date_compact}')[0].lower()
                    for _, filename in instruments.values()}
        primary_prefix = '' if auto_stations else (filename or 'dun_lemi{date_compact}vsec.sec').split('{date_compact}')[0].lower()
        for prefix, cadence in (() if auto_stations else (('val', 'pmin'), ('flo', 'vsec'))):
            if prefix not in prefixes and prefix != primary_prefix:
                resolution = cadence[-3:]
                instruments[f'{prefix}_{cadence}'] = (f'{prefix.upper()} ({cadence})',
                    f'{prefix}{{date_compact}}{cadence}.{resolution}')
        for identifier, (label, archive_filename) in instruments.items():
            if not auto_stations and archive_filename == (filename or 'dun_lemi{date_compact}vsec.sec'):
                continue
            prefix = archive_filename.split('{date_compact}')[0]
            if prefix.lower() == primary_prefix:
                continue
            metadata = get_site_metadata(prefix)
            name = metadata['station_name'] if metadata else prefix.upper()
            item = Monitor(source, remote, interval, xyz_scale, temperature_key,
                           limit, archive_filename, f'{name} (IAGA {label.split("(")[-1]}',
                           False, prefix if metadata else None, True, archive_layout)
            item.station_from_header = metadata is None
            with monitor_lock:
                if any(existing.iaga_archive and existing.filename and
                       existing.filename.split('{date_compact}')[0].lower() == prefix.lower()
                       for existing in monitors.values()):
                    continue
                monitors.setdefault(identifier, item)
        return error

    refresh_lock = threading.Lock()

    def refresh_sources() -> list[str]:
        """Refresh both source lists, retaining prior configuration on errors."""
        errors = []
        if binary_config:
            try:
                reload_binary_sources()
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f'Binary configuration not applied: {exc}')
        error = discover()
        if error:
            errors.append(f'Archive discovery failed: {error}')
        return errors

    def initial_refresh() -> None:
        """Find initial instruments without delaying the web server."""
        with refresh_lock:
            for error in refresh_sources():
                print(error, file=sys.stderr, flush=True)

    class Handler(BaseHTTPRequestHandler):
        """Handle requests for the local dashboard and latest readings."""

        def do_GET(self) -> None:
            """Serve only the dashboard, its logo and the current JSON state."""
            request = urlsplit(self.path)
            params = parse_qs(request.query)
            if request.path == '/api/stations':
                with monitor_lock:
                    body = json.dumps([{'id': key, 'name': item.state['station'], 'dated': item.dated}
                                       for key, item in monitors.items()]).encode()
                kind = 'application/json'
            elif request.path in ('/api/data', '/api/history'):
                identifier = params.get('station', ['main'])[0]
                is_history = request.path == '/api/history'
                if is_history and not archive_slot.acquire(blocking=False):
                    self.send_error(429, 'Another archive request is running; please try again shortly')
                    return
                try:
                    item = activate(identifier, pin=is_history)
                except RuntimeError as exc:
                    if is_history:
                        archive_slot.release()
                    self.send_error(503, str(exc))
                    return
                if item is None:
                    if is_history:
                        archive_slot.release()
                    self.send_error(404, 'Unknown instrument')
                    return
                if is_history:
                    try:
                        body = json.dumps(archive_window(item, params.get('start', [''])[0],
                                                         params.get('end', [''])[0]), allow_nan=False).encode()
                    except (ValueError, OverflowError) as exc:
                        self.send_error(400, str(exc))
                        return
                    finally:
                        release_history(identifier, item)
                        archive_slot.release()
                    kind = 'application/json'
                else:
                    if not data_slots.acquire(blocking=False):
                        self.send_error(429, 'Dashboard is busy; please retry')
                        return
                    try:
                        with item.lock:
                            version = repr((identifier, item.state['station'], item.state['source'],
                                            item.state['updated'], item.state['error'], item.state['history_warnings'],
                                            item.state['k']['updated']))
                            etag = '"' + hashlib.sha256(version.encode()).hexdigest() + '"'
                            if self.headers.get('If-None-Match') == etag:
                                self.send_response(304)
                                self.send_header('ETag', etag)
                                self.end_headers()
                                return
                            body = json.dumps(item.state, allow_nan=False).encode()
                        # Bound concurrent large encoded responses, including slow clients.
                        self.connection.settimeout(30)
                        self.send_response(200)
                        self.send_header('Content-Type', 'application/json')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header("ETag", etag)
                        self.send_header('Content-Length', str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    finally:
                        data_slots.release()
                    return
            elif request.path in ("/", "/index.html"):
                body, kind = (ASSETS / "index.html").read_bytes(), "text/html; charset=utf-8"
            elif self.path == "/magie-logo-white.png":
                body, kind = (ASSETS / "magie-logo-white.png").read_bytes(), "image/png"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            if request.path == "/api/data":
                self.send_header("ETag", etag)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            """Refresh sources or stop this instance with its private credential."""
            if self.path == '/api/refresh-sources':
                if self.headers.get('X-Magie-Refresh') != '1':
                    self.send_error(403)
                    return
                if not refresh_lock.acquire(blocking=False):
                    self.send_error(409, 'A source refresh is already running')
                    return
                try:
                    errors = refresh_sources()
                finally:
                    refresh_lock.release()
                body = json.dumps({'errors': errors}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            supplied = self.headers.get("X-Magie-Control", "")
            if self.path != "/api/shutdown" or not hmac.compare_digest(supplied, control_token):
                self.send_error(403)
                return
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        is_display = _existing_display(port)
        print(f"Port {port} is already in use" + (" by a MagIE display." if is_display else "."))
        if not sys.stdin.isatty():
            print("No interactive terminal is available. Choose a different --port or stop the existing service.", file=sys.stderr)
            raise OSError(exc.errno, f'Port {port} is already in use') from exc
        print("1. Start another display on an available port")
        if is_display:
            print("2. Stop the existing display and start this one")
            print(f"3. Cancel and use http://127.0.0.1:{port}/")
        else:
            print("3. Cancel and leave the existing service running")
        while True:
            try:
                choice = input("Choose 1, 2 or 3: " if is_display else "Choose 1 or 3: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nCancelled.")
                return
            if choice == "3":
                print("Existing service left running.")
                return
            if choice == "1":
                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                break
            if choice == "2" and is_display:
                if not _stop_existing_display(port):
                    print("Cannot stop that display automatically. It may be an older version or owned by another user; stop it in its terminal and retry.", file=sys.stderr)
                    return
                deadline = time.monotonic() + 5
                while True:
                    try:
                        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
                        break
                    except OSError as retry:
                        if retry.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.1)
                break
            print("Please choose one of the listed options.")
    port = server.server_address[1]
    control_path = None
    try:
        control_path = _control_path(port)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(control_path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as token_file:
            os.fchmod(token_file.fileno(), 0o600)
            token_file.write(control_token)
    except (OSError, AttributeError) as exc:
        control_path = None
        print(f"Automatic replacement is unavailable: {exc}", file=sys.stderr)
    if not auto_stations:
        activate('main')
    if iaga_archive or binary_config:
        threading.Thread(target=initial_refresh, daemon=True).start()
    threading.Thread(target=reap_idle, daemon=True).start()
    print(f"LEMI dashboard: http://127.0.0.1:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_event.set()
        server.server_close()
        with monitor_lock:
            for item in monitors.values():
                item.stop()
        try:
            if control_path is not None and control_path.read_text(encoding="ascii") == control_token:
                control_path.unlink()
        except OSError:
            pass


@enforce_types(archive_source=_PATH_TYPES, remote=bool, archive_layout=str,
               binary_config=(str, os.PathLike, type(None)), interval=_NUMBER_TYPES,
               limit=int, port=int, idle_timeout=_NUMBER_TYPES, max_active=(int, type(None)))
def run_live_display(archive_source: str | os.PathLike[str], *, remote: bool = False,
                     archive_layout: str = "{year}/{month}/{day}/iaga2002",
                     binary_config: str | os.PathLike[str] | None = None,
                     interval: float = 1, limit: int = 259200, port: int = 8765,
                     idle_timeout: float = 300, max_active: int | None = None) -> None:
    """Run the live multi-magnetometer dashboard on the local machine.

    Parameters
    ----------
    archive_source : str or os.PathLike
        IAGA archive root, or ``host:/absolute/path`` when ``remote`` is true.
    remote : bool, optional
        Copy IAGA files over SSH; default false.
    archive_layout : str, optional
        Relative UTC date template below the archive root. Supports ``year``,
        ``month``, ``day``, ``date`` and ``date_compact`` placeholders.
    binary_config : str, os.PathLike or None, optional
        TOML file listing optional binary sources. The page's refresh button
        reloads it and rescans the archive without restarting the server.
    interval : int or float, optional
        Target live polling interval in seconds; default one second.
    limit : int, optional
        Maximum retained live samples per instrument; default 259200.
    port : int, optional
        Local HTTP port, default 8765.
    idle_timeout : int or float, optional
        Seconds without a viewer before stopping an instrument and releasing
        its cache; default 300. Active historical requests prevent eviction.
    max_active : int or None, optional
        Optional maximum different instruments polled concurrently. None
        (the default) imposes no instrument count limit.
        Additional viewers of the same instrument share its worker and cache.

    Raises
    ------
    TypeError
        An argument has an unsupported type.
    ValueError
        The source, layout, interval, limit or port is invalid.
    OSError
        The HTTP server cannot bind its port.

    Notes
    -----
    Blocks until interrupted. The server listens on localhost and is intended
    for a trusted environment. Missing K metadata or files are reported in the
    dashboard; no archive files are modified.
    """
    source = os.fsdecode(archive_source)
    if not source.strip() or (remote and (source.startswith('-') or ':' not in source
                                          or not source.split(':', 1)[1].startswith('/'))):
        raise ValueError('archive_source must be a non-empty local path or host:/absolute/path')
    if not math.isfinite(interval) or interval <= 0 or limit <= 0:
        raise ValueError('interval and limit must be positive')
    if not math.isfinite(idle_timeout) or idle_timeout <= 0 or (max_active is not None and max_active <= 0):
        raise ValueError('idle_timeout and max_active must be positive')
    if not 1 <= port <= 65535:
        raise ValueError('port must be between 1 and 65535')
    archive_directory(source, '2000-01-01', archive_layout)
    _serve_display(source=source, remote=remote, interval=interval, xyz_scale=1,
                   temperature_key='t1', limit=limit, filename=None, station='Magnetometer',
                   preserve_xyz_divisors=True, k_site=None, iaga_archive=True,
                   archive_layout=archive_layout,
                   binary_config=os.fsdecode(binary_config) if binary_config is not None else None,
                   auto_stations=True, port=port, lemi_ssh=None, lemi_local=None,
                   lemi_filename='LEMI018_3_0001_{date}.bin', binary_local=[], binary_ssh=[],
                   idle_timeout=idle_timeout, max_active=max_active)


if __name__ == "__main__":
    main()
