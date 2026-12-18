"""Stress-test instrumentation: CA2FL (server-side cache) vs CA2FL with client-side caches.

This file is executed inside the simulator's namespace (run_stress.py does that), so it can use Server, Client,
state_bytes, torch, np, time and heapq from simulator.ipynb. Neither the simulator nor the approach notebooks are
changed: the two abilities below are attached as mixins, the same way approaches add abilities.

What changes compared with the normal simulator
-----------------------------------------------
1. The server's own work is part of the simulated clock (QueuedServer).
   In simulator.ipynb, on_update takes zero simulated time, so a server that is slow to aggregate is never late.
   Here the server handles ONE update at a time, and handling it takes the REAL time on_update took on this machine
   (times `server_time_scale` from the settings file). Updates that arrive while the server is busy wait in a FIFO
   receive queue. A client is given its next job only after the server has handled its update (back-pressure),
   so at most `concurrency` updates can be waiting.
2. Much more is measured, per update and per evaluation (QueuedServer, TimedClient, BaseTimer):
   real seconds of every on_update call and of every aggregation, receive-queue length and waiting time,
   update age in simulated seconds, server and client memory, the client's extra work to prepare its upload,
   and at the end how far the server's running average h is from the true average of all client caches.

Nothing here changes how an approach aggregates.
"""

# SERVER_DONE: the server has finished handling a client's update; the client may start its next job.
STRESS_PRIORITY = {"DOWNLOAD_DONE": 0, "SERVER_DONE": 1, "UPDATE_ARRIVED": 2, "SLICE": 3, "START": 4}


class BaseTimer:
    """Innermost client mixin: times the simulator's own make_update (copying the trained weights to the CPU),
    so that TimedClient can report only the work an approach adds on top of it."""

    def make_update(self, server_version, now):
        t0 = time.perf_counter()
        u = super().make_update(server_version, now)
        self._copy_seconds = time.perf_counter() - t0
        return u


class TimedClient:
    """Outermost client mixin: real training time of each job and the real time spent preparing the upload."""

    def begin(self, *args, **kwargs):
        super().begin(*args, **kwargs)
        self.train_real = 0.0

    def train_for(self, start, quantum):
        t0 = time.perf_counter()
        n = super().train_for(start, quantum)
        self.train_real += time.perf_counter() - t0
        return n

    def make_update(self, server_version, now):
        t0 = time.perf_counter()
        u = super().make_update(server_version, now)
        u.delta                                    # both variants upload an update computed on the client
        u.client_prepare_seconds = time.perf_counter() - t0 - self._copy_seconds
        u.client_train_seconds = self.train_real
        u.client_cache_bytes = state_bytes(getattr(self, "cache", None) or {})
        u.delta_nonfinite = not all(torch.isfinite(d).all() for d in u.delta.values())   # diagnostic, not timed
        return u


class QueuedServer:
    """Single-threaded server whose handling time is part of the simulated clock (see the module docstring)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale = float(getattr(self.S, "server_time_scale", 1.0))
        self.free_at = 0.0                       # simulated time at which the server finishes its current update
        self.busy_seconds = 0.0                  # simulated seconds the server spent handling updates
        self.waiting = set()                     # clients whose update is in the receive queue
        self.queue_peak = 0
        self.aggregations = 0
        self.server_peak_bytes = 0
        # bytes of one uploaded update (the same in both variants: one model-sized tensor set)
        self.update_bytes = sum(v.numel() * v.element_size() for v in self.model.values() if torch.is_floating_point(v))

    def _push(self, when, kind, cid):
        heapq.heappush(self.queue, (float(when), STRESS_PRIORITY[kind], next(self.counter), kind, cid))

    def _begin(self, c):
        c.dispatch_time = self.time
        super()._begin(c)

    # ---------- memory ----------
    def _algorithm_bytes(self):
        """Memory the approach needs on the server. CA2FL needs its buffered updates (it aggregates them later);
        the client-cache variant keeps its buffer only so the simulator can record metrics, so it is not counted."""
        a = vars(self.approach)
        keep = {k: v for k, v in a.items() if k != "buffer"}
        held = state_bytes(keep)
        if not getattr(self.approach, "buffer_for_metrics_only", False):
            held += len(a.get("buffer", [])) * self.update_bytes
        return held

    def _evaluate(self):
        super()._evaluate()
        t0 = time.perf_counter()
        algo = self._algorithm_bytes()
        queue = len(self.waiting) * self.update_bytes
        self.server_peak_bytes = max(self.server_peak_bytes, algo + queue)
        caches = [state_bytes(getattr(c, "cache", None) or {}) for c in self.clients]
        self.metrics[-1].update(
            server_state_mb=algo / 1e6,                       # algorithm state (caches, h, buffer)
            queue_len=len(self.waiting), queue_mb=queue / 1e6,
            server_memory_mb=(algo + queue) / 1e6, server_peak_mb=self.server_peak_bytes / 1e6,
            queue_peak=self.queue_peak, aggregations=self.aggregations,
            server_busy_seconds=self.busy_seconds,
            server_utilisation=self.busy_seconds / self.time if self.time > 0 else 0.0,
            client_cache_total_mb=sum(caches) / 1e6, client_cache_max_mb=max(caches) / 1e6,
            clients_with_cache=sum(b > 0 for b in caches), model_mb=self.update_bytes / 1e6,
            torch_threads=torch.get_num_threads())
        self._excluded += time.perf_counter() - t0

    def _h_error(self):
        """Largest absolute difference between the server's h (plus pending uploads) and the true average of all caches."""
        a = self.approach
        if not hasattr(a, "h"):
            return float("nan")
        caches = a.cache if hasattr(a, "cache") else [getattr(c, "cache", None) for c in self.clients]
        n, err = len(self.clients), 0.0
        for k, h in a.h.items():
            if not torch.is_floating_point(h):
                continue
            true = sum((c[k] for c in caches if c), torch.zeros_like(h)) / n
            # client-cache variant: uploads of the unfinished buffer are already in the client caches, not yet in h
            pending = getattr(a, "total", {}).get(k)
            expected = h if pending is None else h + pending / n
            err = max(err, (true - expected).abs().max().item())
        return err

    # ---------- event loop (same as Server.run, plus the receive queue and SERVER_DONE) ----------
    def _handle(self, c, when):
        self.received += 1
        u = c.make_update(self.version, when)
        version_before = self.version
        t0, skipped = time.perf_counter(), self._excluded
        self.approach.on_update(self, u)
        real = time.perf_counter() - t0 - (self._excluded - skipped)     # evaluation time is not server work
        cost = real * self.scale
        self.server_seconds += real
        self.busy_seconds += cost
        self.free_at = when + cost
        aggregated = self.version != version_before
        self.aggregations += aggregated
        self.update_log.append(dict(
            update=self.received, client=u.client_id, staleness=u.staleness, trained_version=u.trained_version,
            samples=u.samples, download_time=u.download_time, arrival_time=c.arrival_time, process_time=when,
            done_time=self.free_at, queue_wait=when - c.arrival_time, age_seconds=self.free_at - c.dispatch_time,
            server_real_seconds=real, aggregated=aggregated, version=self.version,
            batches=u.batches, train_loss=u.train_loss, client_train_seconds=u.client_train_seconds,
            client_prepare_seconds=u.client_prepare_seconds, client_cache_bytes=u.client_cache_bytes,
            delta_nonfinite=int(u.delta_nonfinite), nonfinite_skipped=int(getattr(u, "nonfinite", False))))
        self._push(self.free_at, "SERVER_DONE", c.id)

    def run(self):
        S, q = self.S, self.S.time_quantum
        self._evaluate()
        self.approach.start(self)
        while self.queue:
            if S.max_updates is not None and self.received >= S.max_updates:
                break
            if S.max_time is not None and self.queue[0][0] > S.max_time:
                break
            when, _, _, kind, cid = heapq.heappop(self.queue)
            self.time, c = when, self.clients[cid]
            if kind == "START":
                self.train(cid)
            elif kind == "DOWNLOAD_DONE":
                if self.approach.copy_model_at == "download":
                    self._begin(c)
                c.download_time = c.ready_time = when
                self._push(when, "SLICE", cid)
            elif kind == "SLICE":
                c.train_for(when, q)
                if c.finished:
                    self._push(c.arrival_time, "UPDATE_ARRIVED", cid)
                else:
                    self._push(max(when + q, c.ready_time), "SLICE", cid)
            elif kind == "UPDATE_ARRIVED":
                if when < self.free_at:                    # server busy: wait in the receive queue (FIFO)
                    self.waiting.add(cid)
                    self.queue_peak = max(self.queue_peak, len(self.waiting))
                    self._push(self.free_at, "UPDATE_ARRIVED", cid)
                    continue
                self.waiting.discard(cid)
                self._handle(c, when)
            elif kind == "SERVER_DONE":
                c.busy = False
                self.approach.client_free(self, c)
        if self.metrics[-1]["version"] != self.version:
            self._evaluate()
        self.metrics[-1].update(h_error=self._h_error(), wall_total_seconds=time.perf_counter() - self.wall0)
