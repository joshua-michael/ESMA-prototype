"""
presence.py

This is what stops ESMA from being purely reactive. As long as you leave
this process open -- even if you're not typing anything -- this thread
keeps running:

- Every AMBIENT_TICK_INTERVAL_SEC: sense machine state, log it to
  episodic memory if something shows up. Cheap (just psutil), fine to
  run often.
- Every SPONTANEOUS_REFLECTION_INTERVAL_SEC: reflect on its own, with no
  one asking it to. This calls the real LLM -- genuinely uses your
  laptop's CPU/GPU in the background. Deliberately far less frequent
  than the ambient tick.

Why two separate intervals instead of one: if everything ran every 5
minutes, that means an active LLM call in the background every 5 minutes
-- your laptop would feel heavy continuously, quietly running up "the
experiment has been running a long time and you didn't notice the real
load it was causing." They're split so the computational cost stays
proportional to how often each thing actually happens.

`activity_lock` is deliberately shared with the interactive loop in
esma.py -- so this thread and a live chat turn never write to
memory.json or call Ollama at the same time.
"""

import threading
import time

import config
import memory
import reflection


class PresenceLoop:
    def __init__(self, mem, sensor, activity_lock):
        self._mem = mem
        self._sensor = sensor
        self._activity_lock = activity_lock
        self._last_ambient_tick = time.time()
        self._last_reflection_tick = time.time()
        self._stop_flag = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="esma-presence")

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_flag.set()

    # ---------- internal ----------

    def _run(self):
        while not self._stop_flag.is_set():
            self._stop_flag.wait(config.PRESENCE_CHECK_INTERVAL_SEC)
            if self._stop_flag.is_set():
                break

            now = time.time()

            if now - self._last_ambient_tick >= config.AMBIENT_TICK_INTERVAL_SEC:
                self._last_ambient_tick = now
                self._ambient_tick()

            if now - self._last_reflection_tick >= config.SPONTANEOUS_REFLECTION_INTERVAL_SEC:
                self._last_reflection_tick = now
                self._spontaneous_reflection()

    def _ambient_tick(self):
        with self._activity_lock:
            lines = self._sensor.ambient()
            if lines:
                memory.add_episodic(self._mem, "\n".join(lines), kind="sensation")

    def _spontaneous_reflection(self):
        # Non-blocking acquire: if an interactive turn is in progress,
        # just skip this cycle instead of queuing and delaying the
        # response to the user.
        acquired = self._activity_lock.acquire(blocking=False)
        if not acquired:
            return
        try:
            reflection.run_reflection(self._mem)
        except Exception:
            pass  # a background thread must never take down the main process
        finally:
            self._activity_lock.release()
