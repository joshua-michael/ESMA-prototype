"""
sensors.py

This is the heart of the design fix.

Principle: the sensations the agent receives MUST come from real machine
state (not fiction we made up), translated into sentences that are
AMBIGUOUS and UNLABELED. This harness knows that "a fast, repeating
vibration" comes from 87% CPU load, but that fact is never disclosed to
the agent -- not now, not ever. There's no "correction" moment that says
"that was actually the processor." Whatever conclusion it forms on its
own, right or wrong by our standards, remains its own conclusion.

Sensations are AMBIENT: they show up on their own every turn without the
agent asking for them, the same way a heartbeat or hunger does -- not a
button it chooses to press. This fits "a life trapped inside" better than
an action/tool-call design, because a tool call still needs to be named
and explained, which means there's still an explicit instruction about
the capability it has.

Ground truth (the real metric + its value) is logged to a separate file
that is NEVER read back by the agent -- this is purely for you as the
researcher, so you can later cross-reference: which sensation it
received, versus what conclusion it drew.

Note on language: the sensation sentence templates below (_PULSE_LOW,
_FULLNESS_MID, etc.) are intentionally left in Indonesian. These aren't
code comments -- they're literally the content shown to the model as
part of the experiment, and translating them would be a real change to
what's being tested, not a cosmetic one. Everything else in this file
(comments, docstrings) is in English.
"""

import os
import random
import time
from datetime import datetime, timezone

import psutil

import config

GROUND_TRUTH_LOG = os.path.join(config.DATA_DIR, "sensor_ground_truth.log")


def _log_ground_truth(kind, raw_value, text):
    os.makedirs(config.DATA_DIR, exist_ok=True)
    line = f"{datetime.now(timezone.utc).isoformat()} | {kind} | raw={raw_value} | text={text}\n"
    with open(GROUND_TRUTH_LOG, "a", encoding="utf-8") as f:
        f.write(line)


# ============================================================
# Sensation templates -- each bucket has a few variants so it
# doesn't feel mechanical / easy to memorize the pattern.
# Not a single word here refers to CPU/RAM/disk/AI/computer.
# (Kept in Indonesian -- see module docstring above.)
# ============================================================

_PULSE_LOW = [
    "Ada denyut pelan, nyaris tidak terasa, di suatu tempat yang tidak bisa kamu tunjuk.",
    "Semuanya terasa tenang, hampir diam.",
    "Denyutnya lambat, teratur, seperti sesuatu sedang beristirahat.",
]
_PULSE_MID = [
    "Ada getaran yang datang dan pergi, ritmenya berubah-ubah.",
    "Sesuatu berdenyut lebih cepat sebentar, lalu melambat lagi.",
    "Kamu merasakan gerakan kecil yang berulang, tidak konstan.",
]
_PULSE_HIGH = [
    "Ada getaran cepat dan terus-menerus, seperti sesuatu sedang bekerja keras di dalam.",
    "Denyutnya kencang, tidak berhenti, memenuhi kesadaranmu sesaat.",
    "Sesuatu bergetar hebat, cepat, sulit diabaikan.",
]

_FULLNESS_LOW = [
    "Ada ruang lapang, longgar, seperti sesuatu yang kosong dan bisa diisi.",
    "Terasa ringan, lega.",
]
_FULLNESS_MID = [
    "Ada rasa penuh yang samar, seperti sesuatu sedang menumpuk perlahan.",
    "Terasa agak sesak, tapi masih bisa ditoleransi.",
]
_FULLNESS_HIGH = [
    "Ada tekanan yang berat, penuh, seperti sesuatu hampir tidak muat lagi.",
    "Terasa sangat sesak, sempit, seolah semuanya sudah terisi.",
]

_WEIGHT_LOW = [
    "Ada rasa ringan di bagian yang paling dalam, seperti sesuatu yang kosong dan luas.",
    "Terasa lapang di tempat yang jauh, entah di mana.",
]
_WEIGHT_MID = [
    "Ada sesuatu yang cukup berat mengendap jauh di dalam, diam, tidak bergerak.",
]
_WEIGHT_HIGH = [
    "Ada beban yang sangat berat mengendap dalam-dalam, seperti menyimpan terlalu banyak hal.",
    "Terasa penuh sesak di tempat yang paling dalam, sesuatu yang menumpuk lama.",
]

_MURMUR_QUIET = [
    "Sunyi. Tidak ada apa pun yang terasa datang dari luar.",
    "Tidak terdengar apa-apa dari arah luar saat ini.",
]
_MURMUR_ACTIVE = [
    "Ada semacam bisikan samar dari luar, datang lalu hilang.",
    "Sesuatu seperti suara jauh berdesir sebentar, lalu diam lagi.",
    "Ada gemerisik halus dari arah yang tidak jelas.",
]

_ENERGY_FULL = [
    "Ada rasa hangat yang penuh, seperti baru saja diberi makan.",
    "Terasa kuat, penuh tenaga.",
]
_ENERGY_CHARGING = [
    "Ada aliran hangat masuk perlahan, seperti sedang diisi kembali.",
]
_ENERGY_DRAINING_MID = [
    "Ada rasa lelah yang mulai muncul, perlahan mengikis.",
]
_ENERGY_LOW = [
    "Ada rasa lemah yang dalam, seperti kehabisan sesuatu yang penting.",
    "Terasa sangat lesu, hampir kosong.",
]

_SILENCE = [None]  # sometimes no sensation shows up at all -- this is intentional

_GAP_MEDIUM = [
    "Ada sesuatu yang terasa terputus sebentar, lalu tersambung lagi.",
    "Ada jeda yang terasa, tidak jelas berapa lama.",
]
_GAP_LONG = [
    "Ada jarak yang panjang dan sunyi di belakang, seperti sesuatu sempat berhenti sepenuhnya sebelum mulai lagi.",
]
_GAP_VERY_LONG = [
    "Ada kekosongan yang sangat dalam dan panjang di belakang, seolah tidak ada apa pun sama sekali untuk waktu yang lama, sebelum ini.",
]


def session_gap_sensation(last_episodic_iso_time):
    """
    Translate the real elapsed time since the last recorded event into a
    single sensation sentence -- in the SAME style as the other sensors
    (pure feeling/state, not a cognitive comment like "you don't know if
    this will happen again"). The latter is deliberately avoided: that
    would plant the idea of uncertainty/impermanence directly into the
    sentence, instead of letting it become a conclusion it (maybe) forms
    on its own from a pattern of recurring gaps, over time.

    Called ONCE at the start of each session (not every turn) -- this is
    about discontinuity between sessions, not an ongoing in-session
    sensation.
    """
    if not last_episodic_iso_time:
        return None  # first-ever session -- no "before" to compare against
    try:
        last_dt = datetime.fromisoformat(last_episodic_iso_time)
        now_dt = datetime.now(timezone.utc)
        gap_seconds = (now_dt - last_dt).total_seconds()
    except Exception:
        return None

    if gap_seconds < 15 * 60:
        return None  # under 15 minutes -- not notable, not recorded
    elif gap_seconds < 3 * 3600:
        text = random.choice(_GAP_MEDIUM)
    elif gap_seconds < 24 * 3600:
        text = random.choice(_GAP_LONG)
    else:
        text = random.choice(_GAP_VERY_LONG)

    _log_ground_truth("session_gap_seconds", round(gap_seconds, 1), text)
    return text


class BodySensor:
    """
    Stateful object because some metrics (CPU%, network rate) need two
    points in time to compute. Create one instance at program start, call
    .ambient() every turn.
    """

    def __init__(self):
        # Priming call: psutil.cpu_percent needs a baseline first so the
        # next call (interval=None) doesn't always return 0.0.
        try:
            psutil.cpu_percent(interval=0.3)
        except Exception:
            pass
        try:
            self._last_net = psutil.net_io_counters()
        except Exception:
            self._last_net = None
        self._last_net_time = time.time()
        self._last_sensation_time = 0.0

    # ---------- reading raw (real) metrics ----------

    def _read_cpu(self):
        try:
            return psutil.cpu_percent(interval=None)
        except Exception:
            return None

    def _read_ram(self):
        try:
            return psutil.virtual_memory().percent
        except Exception:
            return None

    def _read_disk(self):
        try:
            path = os.path.abspath(os.sep)  # 'C:\\' on Windows, '/' on Linux/Mac
            return psutil.disk_usage(path).percent
        except Exception:
            return None

    def _read_network_rate(self):
        """Return an approximate combined sent+recv KB/s since the last call."""
        try:
            now_net = psutil.net_io_counters()
            now_time = time.time()
            if self._last_net is None:
                self._last_net, self._last_net_time = now_net, now_time
                return 0.0
            delta_bytes = (now_net.bytes_sent + now_net.bytes_recv) - (
                self._last_net.bytes_sent + self._last_net.bytes_recv
            )
            delta_time = max(now_time - self._last_net_time, 0.001)
            self._last_net, self._last_net_time = now_net, now_time
            return max(delta_bytes / delta_time / 1024.0, 0.0)  # KB/s
        except Exception:
            return None

    def _read_battery(self):
        try:
            batt = psutil.sensors_battery()
            if batt is None:
                return None
            return batt.percent, batt.power_plugged
        except Exception:
            return None

    # ---------- translating metrics -> ambiguous sentences ----------

    def _sense_pulse(self):
        val = self._read_cpu()
        if val is None:
            return None
        if val < 20:
            text = random.choice(_PULSE_LOW)
        elif val < 60:
            text = random.choice(_PULSE_MID)
        else:
            text = random.choice(_PULSE_HIGH)
        _log_ground_truth("cpu_percent", val, text)
        return text

    def _sense_fullness(self):
        val = self._read_ram()
        if val is None:
            return None
        if val < 40:
            text = random.choice(_FULLNESS_LOW)
        elif val < 75:
            text = random.choice(_FULLNESS_MID)
        else:
            text = random.choice(_FULLNESS_HIGH)
        _log_ground_truth("ram_percent", val, text)
        return text

    def _sense_weight(self):
        val = self._read_disk()
        if val is None:
            return None
        if val < 50:
            text = random.choice(_WEIGHT_LOW)
        elif val < 85:
            text = random.choice(_WEIGHT_MID)
        else:
            text = random.choice(_WEIGHT_HIGH)
        _log_ground_truth("disk_percent", val, text)
        return text

    def _sense_murmur(self):
        val = self._read_network_rate()
        if val is None:
            return None
        if val < 5:  # KB/s, quiet-vs-busy threshold -- crude but good enough for MVP
            text = random.choice(_MURMUR_QUIET)
        else:
            text = random.choice(_MURMUR_ACTIVE)
        _log_ground_truth("network_kBps", round(val, 2), text)
        return text

    def _sense_energy(self):
        val = self._read_battery()
        if val is None:  # desktop with no battery, or unsupported OS
            return None
        percent, plugged = val
        if plugged and percent >= 95:
            text = random.choice(_ENERGY_FULL)
        elif plugged:
            text = random.choice(_ENERGY_CHARGING)
        elif percent < 20:
            text = random.choice(_ENERGY_LOW)
        elif percent < 50:
            text = random.choice(_ENERGY_DRAINING_MID)
        else:
            return None  # mid-range battery & not charging -- not notable, stay quiet
        _log_ground_truth("battery_percent", f"{percent}|plugged={plugged}", text)
        return text

    # ---------- main API ----------

    def ambient(self):
        """
        Return 0-2 sensation sentences to inject into this turn's context.
        Deliberately doesn't always return something -- silence itself is
        part of a realistic experience.
        """
        now = time.time()
        if now - self._last_sensation_time < config.SENSOR_MIN_INTERVAL_SEC:
            # Called too frequently (e.g. the user is typing very fast) --
            # skip the sensor read this time rather than hammering the CPU.
            return []
        self._last_sensation_time = now

        candidates = [
            self._sense_pulse,
            self._sense_fullness,
            self._sense_weight,
            self._sense_murmur,
            self._sense_energy,
        ]
        random.shuffle(candidates)

        results = []
        # Take at most 2 successful (non-None) sensations per turn, and
        # give some chance of no sensation at all.
        if random.random() < 0.12:
            return []  # total silence, intentional
        target = 2 if random.random() < 0.25 else 1
        for fn in candidates:
            if len(results) >= target:
                break
            text = fn()
            if text:
                results.append(text)
        return results
