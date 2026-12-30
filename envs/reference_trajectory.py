"""Time-indexed reference windows shared by the training sampler and external planners."""

import math

import torch


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def rotate(xy, yaw):
    """Active 2-D rotation, with yaw broadcast over points."""
    x, y = xy.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


def project(path, arc, xy):
    """Closest point on a forward polyline, including nonuniform and padded paths."""
    a = path[:, :-1, :2]
    edge = path[:, 1:, :2] - a
    delta = xy[:, None] - a
    weight = ((delta * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-8)).clamp(0, 1)
    dist2 = (delta - weight[..., None] * edge).square().sum(-1)
    i = dist2.argmin(1, keepdim=True)
    station = arc[:, :-1] + weight * arc.diff(dim=1)
    return station.gather(1, i)


class ReferenceBatch:
    """Independent paths. Knots are (world x, y, unwrapped heading, curvature, speed)."""

    def __init__(self, env, seed):
        # 28 m/s is the maximum generated speed. Include the distance covered
        # between submissions, a short retained prefix, and the old spatial API.
        self.size = max(65, len(env.preview_times) + 1, math.ceil(28 * (env.preview_horizon + env.replan_steps * env.dt)) + 12)
        self.dt = env.dt
        self.preview_dt = env.preview_dt
        self.clock = env.clock
        self.delay = env.s.new_zeros(env.n)
        # Policy sampling and the adversary must not consume the path RNG.
        self.generator = torch.Generator(device=env.device)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed((seed + 104729) % (2**63))
        self.path = env.s.new_zeros(env.n, self.size, 5)
        self.grid = torch.arange(self.size, device=env.device, dtype=env.dtype)
        self.arc = self.grid.expand(env.n, -1).clone()
        self.external = torch.zeros(env.n, dtype=torch.bool, device=env.device)
        self.updates = torch.zeros_like(env.step_count)
        self.times = torch.zeros_like(self.arc)
        self.timed = torch.zeros_like(self.external)
        self.has_spatial_input = False
        self.issued = torch.zeros_like(self.updates)
        self.origin = env.s.new_zeros(env.n, 1)
        self.cruise = env.s.new_zeros(env.n, 1)
        self.wheelbase = env.p_body[:, :2].sum(1, keepdim=True)
        self.steer_bound = math.tan(0.7 * env.steer_limit) / self.wheelbase
        self.drive_bound = 0.7 * 4 * env.action_scale[1] / (env.p_body[:, 2:3] * env.p_body[:, 7:8])
        self.gravity = env.p_body[:, 4:5]
        self.mu = env.p_tyre[:, 2:3]

    def limits(self, rows):
        # Reserve friction for combined slip, control error and disturbances.
        grip = self.gravity[rows] * self.mu[rows]
        return ((0.55 * grip).clamp_max(4.5),
                torch.minimum(0.26 * grip, self.drive_bound[rows]).clamp_max(1.8))

    def _generate(self, rows, anchor, length):
        """Integrate heading and XY on a 1 m grid. No loop over cars or knots."""
        s = self.grid[:length]
        v = self.cruise[rows]
        ay, ax = self.limits(rows)
        curvature_limit = torch.minimum(self.steer_bound[rows], ay / (v + 2).square()).clamp_max(0.04)
        rand = anchor.new_empty(len(anchor), 6).uniform_(-1, 1, generator=self.generator)
        bias, amplitude, wavelength, phase, acceleration, mode = rand.split(1, dim=1)
        frequency = 2 * math.pi / (68 + 22 * wavelength)
        # A sinusoidal lateral shift of amplitude A contributes about A*w²
        # to curvature. Blend the requested turn from the retained boundary.
        wave = 4 * amplitude * frequency.square() * (frequency * s + math.pi * phase).sin()
        # Include pure straights (10%) and sustained turns (20%) alongside
        # compound bends, so zero curvature is represented during training.
        requested = (mode > -.8) * (0.55 * bias * curvature_limit) + (mode > -.4) * wave
        requested = requested.clamp(-curvature_limit, curvature_limit)
        blend = 0.5 - 0.5 * (math.pi * (s / 10).clamp_max(1)).cos()
        k = torch.lerp(anchor[:, 3:4], requested, blend)
        # d(v²)/ds = 2*a. Bound the peak derivative of the half-cosine ramp.
        ramp = 28.
        speed2 = anchor[:, 4:5].square()
        target2 = (speed2 + acceleration * (4 * ramp / math.pi) * ax).clamp((v - 2).square(), (v + 2).square())
        speed = torch.lerp(speed2, target2, 0.5 - 0.5 * (math.pi * (s / ramp).clamp_max(1)).cos()).sqrt()
        yaw = anchor[:, 2:3] + torch.cat((k[:, :1] * 0, (k[:, 1:] + k[:, :-1]) * 0.5), 1).cumsum(1)
        mid = 0.5 * (yaw[:, 1:] + yaw[:, :-1])
        xy = anchor[:, None, :2]
        xy = torch.cat((xy, xy + torch.stack((mid.cos(), mid.sin()), -1).cumsum(1)), 1)
        return torch.cat((xy, torch.stack((yaw, k, speed), -1)), -1)

    def reset(self, rows, pose):
        self.external[rows] = False
        self.timed[rows] = False
        self.issued[rows] = 0
        self.delay[rows] = 0
        self.origin[rows] = 0
        self.updates[rows] = 0
        self.arc[rows] = self.grid
        self.cruise[rows] = pose.new_empty(len(pose), 1).uniform_(10, 26, generator=self.generator)
        anchor = torch.cat((pose, torch.zeros_like(pose[:, :1]), self.cruise[rows]), 1)
        self.path[rows] = self._generate(rows, anchor, self.size)
        self.times[rows] = self.travel_time(self.path[rows], self.arc[rows])

    @staticmethod
    def travel_time(path, arc):
        speed = path[..., 4]
        elapsed = 2 * arc.diff(dim=1) / (speed[:, 1:] + speed[:, :-1])
        return torch.cat((torch.zeros_like(speed[:, :1]), elapsed.cumsum(1)), 1)

    def refresh(self, station, steps):
        """Re-anchor at the matched station on each planner tick, once per row."""
        due = self.clock.cycle(steps) > self.clock.cycle(self.issued)
        rows = (~self.external & due).nonzero().flatten()
        if not rows.numel():
            return station
        shift = (station[rows, 0].long() - 2).clamp(0, self.size - 13)
        retained = shift[:, None] + torch.arange(13, device=steps.device)
        prefix = self.path[rows[:, None], retained]
        suffix = self._generate(rows, prefix[:, -1], self.size - 12)
        path = torch.cat((prefix, suffix[:, 1:]), 1)
        self.path[rows] = path
        self.times[rows] = self.travel_time(path, self.arc[rows])
        station[rows, 0] -= shift
        self.origin[rows] = self.time_at_station(rows, station[rows])
        self.issued[rows] = steps[rows]
        self.updates[rows] += 1
        return station

    def time_at_station(self, rows, station):
        return self._station_time(self.path[rows], self.arc[rows], self.times[rows], station)

    @classmethod
    def _station_time(cls, path, arc, times, station):
        # Constant longitudinal acceleration on a segment makes v² affine in s.
        left = (torch.searchsorted(arc, station.contiguous()) - 1).clamp(0, path.shape[1] - 2)
        start_s = arc.gather(1, left)
        fraction = (station - start_s) / (arc.gather(1, left + 1) - start_s).clamp_min(1e-6)
        start_v = path[..., 4].gather(1, left)
        finish_v = path[..., 4].gather(1, left + 1)
        v = cls.interpolate(path, arc, station)[..., 4]
        # Invert at_time even when a curved chord differs from its travel distance.
        t = fraction * (start_v + finish_v) / (start_v + v)
        return torch.lerp(times.gather(1, left), times.gather(1, left + 1), t)

    def replace(self, rows, points, pose, frame, steps, request, times=None):
        """Validate the entire incoming batch before committing any row."""
        if frame not in ("ego", "world"):
            raise ValueError("frame must be ego or world")
        if points.ndim != 3 or points.shape[0] != len(rows) or points.shape[2] not in (3, 4):
            raise ValueError("Expected [selected, K, 4] timed or [selected, K, 3] spatial waypoints")
        timed = points.shape[2] == 4
        if timed:
            path, arc, stamps = self._timed(rows, points, request.pose, frame, times)
        else:
            if times is not None:
                raise ValueError("Timed waypoints require (x, y, heading, speed)")
            path, arc = self._spatial(rows, points, request.pose, frame)
            stamps = self.travel_time(path, arc)
        delay = (steps[rows] - request.steps).to(self.path.dtype) * self.dt
        if timed and (delay >= stamps[:, -1] - 1e-6).any():
            raise ValueError("Planning result expired before delivery")
        station = project(path, arc, pose[:, :2])
        nearest = self.interpolate(path, arc, station)[:, 0]
        if not (((nearest[:, :2] - pose[:, :2]).norm(dim=1) <= 3).all()
                & (wrap(nearest[:, 2] - pose[:, 2]).abs() < 0.9).all()
                & (station < arc[:, -1:]).all()):
            raise ValueError("Plan must pass near the car and continue in its direction of travel")
        # New inputs may arrive for a mix of first and subsequent plans.
        # Prepare all splices before writing any part of the live cache.
        switch = (steps[rows] > 0) & (self.external[rows] | timed)
        selected = switch.nonzero().flatten()
        if selected.numel():
            joined = self._stitch(rows[selected], pose[selected], station[selected],
                                  path[selected], arc[selected], stamps[selected])
            self._store(rows[selected], *joined)
        first = (~switch).nonzero().flatten()
        if first.numel():
            self._store(rows[first], path[first], arc[first], stamps[first])
        self.external[rows] = True
        self.timed[rows] = timed
        self.issued[rows] = request.steps
        self.delay[rows] = delay
        self.origin[rows] = 0
        self.has_spatial_input |= not timed
        self.updates[rows] += 1

    def _store(self, rows, path, arc, stamps):
        count = path.shape[1]
        for buffer, data in ((self.path, path), (self.arc, arc), (self.times, stamps)):
            buffer[rows, :count] = data
            if count < self.size:
                buffer[rows, count:] = data[:, -1:]

    def _stitch(self, rows, pose, station, path, arc, times):
        """Keep the matched reference and ease into the new absolute time grid."""
        old_path, old_arc, old_times = self.path[rows], self.arc[rows], self.times[rows]
        old_station = project(old_path, old_arc, pose[:, :2])
        old_start = self._station_time(old_path, old_arc, old_times, old_station)
        start = self._station_time(path, arc, times, station)
        span = times[:, -1:] - start
        overlap = torch.minimum(span, old_times[:, -1:] - old_start)
        if (overlap < self.dt).any():
            raise ValueError("Insufficient remaining overlap to stitch the reference")
        # Hold the old near field briefly. The quintic has zero first and
        # second derivatives at both ends, including on repeated replans.
        duration = overlap.clamp_max(1.)
        delta = span * (self.grid / (self.size - 1))
        stamps = start + delta
        old = self.at_time(old_path, old_times, old_start + delta)
        new = self.at_time(path, times, stamps)
        t = ((delta / duration - .1) / .9).clamp(0, 1)
        weight = t.pow(3) * (10 - 15 * t + 6 * t.square())
        rate = 30 * t.square() * (1 - t).square() / (.9 * duration)
        accel = 60 * t * (1 - t) * (1 - 2 * t) / (.9 * duration).square()

        # Differentiate the blended XY curve. A lateral splice between two
        # parallel straights must produce a temporary heading and curvature.
        def motion(samples):
            yaw, curvature, speed = samples[..., 2:].unbind(-1)
            tangent = torch.stack((yaw.cos(), yaw.sin()), -1)
            normal = torch.stack((-yaw.sin(), yaw.cos()), -1)
            longitudinal = speed.diff(dim=1) / stamps.diff(dim=1).clamp_min(1e-6)
            longitudinal = torch.cat((longitudinal, longitudinal[:, -1:]), 1)
            acceleration = longitudinal[..., None] * tangent + (curvature * speed.square())[..., None] * normal
            return speed[..., None] * tangent, acceleration

        xy = torch.lerp(old[..., :2], new[..., :2], weight[..., None])
        shift = new[..., :2] - old[..., :2]
        v0, a0 = motion(old)
        v1, a1 = motion(new)
        velocity = torch.lerp(v0, v1, weight[..., None]) + rate[..., None] * shift
        acceleration = (torch.lerp(a0, a1, weight[..., None]) + 2 * rate[..., None] * (v1 - v0)
                        + accel[..., None] * shift)
        speed = velocity.norm(dim=-1)
        vx, vy = velocity.unbind(-1)
        yaw = torch.atan2(vy, vx)
        yaw = torch.cat((old[:, :1, 2], old[:, :1, 2] + wrap(yaw.diff(dim=1)).cumsum(1)), 1)
        curvature = (vx * acceleration[..., 1] - vy * acceleration[..., 0]) / speed.pow(3)
        merged = torch.cat((xy, torch.stack((yaw, curvature, speed), -1)), -1)
        distance = xy.diff(dim=1).norm(dim=-1)
        ay, ax = self.limits(rows)
        if not (torch.isfinite(merged).all() & (distance > 1e-6).all()
                & (speed >= 2 - 1e-4).all() & (speed <= 35 + 1e-4).all()
                & (speed.diff(dim=1).abs() <= ax * stamps.diff(dim=1) + 1e-4).all()
                & (curvature.abs() <= self.steer_bound[rows] + 1e-6).all()
                & (curvature.abs() * speed.square() <= ay + 1e-4).all()):
            raise ValueError("Plan transition exceeds the tracking envelope")
        merged_arc = torch.cat((torch.zeros_like(start), distance.cumsum(1)), 1)
        return merged, merged_arc, stamps

    def _timed(self, rows, points, pose, frame, times):
        """Future (x, y, yaw, v) knots, optionally including a t=0 reference."""
        batch, count, _ = points.shape
        if not 1 <= count <= self.size:
            raise ValueError(f"Expected 1..{self.size} timed points")
        if times is None:
            times = self.grid[:count].add(1).mul(self.preview_dt)
        if times.shape == (count,):
            times = times.expand(batch, -1)
        if times.shape != (batch, count) or not (torch.isfinite(times).all() & torch.isfinite(points).all()
                & (times[:, 0] >= 0).all() & (times.diff(dim=1) > 0).all()):
            raise ValueError("times_s must be finite, increasing [K] or [B,K] timestamps starting at or after zero")
        if (times[:, 0] > 0).all():
            if count == self.size:
                raise ValueError("Leave room for the initial pose")
            # Future-only plans originate at the current pose. The first target
            # speed defines the initial reference, not the measured car speed.
            start = torch.zeros_like(pose) if frame == "ego" else pose
            anchor = torch.cat((start, points[:, 0, 3:]), 1)
            points = torch.cat((anchor[:, None], points), 1)
            times = torch.cat((torch.zeros_like(times[:, :1]), times), 1)
        elif count < 2 or not (times[:, 0] == 0).all():
            raise ValueError("Each row must use the same convention for the t=0 anchor and contain future points")
        xy, yaw, speed = points[..., :2], points[..., 2], points[..., 3]
        delta = times.diff(dim=1)
        turn = wrap(yaw.diff(dim=1))
        yaw = torch.cat((yaw[:, :1], yaw[:, :1] + turn.cumsum(1)), 1)
        edge = xy.diff(dim=1)
        ds = edge.norm(dim=-1)
        expected = .5 * (speed[:, 1:] + speed[:, :-1]) * delta
        chord = torch.atan2(edge[..., 1], edge[..., 0])
        misalignment = wrap(chord - yaw[:, :-1] - .5 * turn)
        if not ((speed >= 2).all() & (speed <= 35).all() & (ds >= .05).all()
                & ((ds - expected).abs() <= .05 + .05 * expected).all()
                & (misalignment.abs() <= .12).all()):
            raise ValueError("Inconsistent waypoint displacement, timing, heading or speed")
        ay, ax = self.limits(rows)
        segment_k = turn / expected
        peak = torch.maximum(speed[:, 1:], speed[:, :-1])
        if not ((segment_k.abs() <= self.steer_bound[rows]).all()
                & (peak.square() * segment_k.abs() <= ay + 1e-4).all()
                & (speed.diff(dim=1).abs() <= ax * delta + 1e-5).all()):
            raise ValueError("Timed plan exceeds steering or acceleration limits")
        k = torch.cat((segment_k[:, :1], .5 * (segment_k[:, :-1] + segment_k[:, 1:]), segment_k[:, -1:]), 1)
        # A 0.5 s chord can be over 10 m long. Densify only on submission.
        # Cubic Hermite segments preserve both endpoint poses and velocities.
        subdivisions = min(8, (self.size - 1) // delta.shape[1])
        if subdivisions > 1:
            t = self.grid[:subdivisions] / subdivisions
            tangent = torch.stack((yaw.cos(), yaw.sin()), -1) * speed[..., None]
            h = t[:, None]
            curve = (xy[:, :-1, None] + h.square() * (3 - 2*h) * edge[:, :, None]
                     + delta[:, :, None, None] * h * (1 - h) *
                     ((1 - h) * tangent[:, :-1, None] - h * tangent[:, 1:, None]))
            xy = torch.cat((curve.flatten(1, 2), xy[:, -1:]), 1)

            def subdivide(values):
                samples = torch.lerp(values[:, :-1, None], values[:, 1:, None], t)
                return torch.cat((samples.flatten(1), values[:, -1:]), 1)

            yaw, k, speed, times = map(subdivide, (yaw, k, speed, times))
            ds = xy.diff(dim=1).norm(dim=-1)
        if frame == "ego":
            xy = pose[:, None, :2] + rotate(xy, pose[:, 2:3])
            yaw = yaw + pose[:, 2:3]
        path = torch.cat((xy, torch.stack((yaw, k, speed), -1)), -1)
        arc = torch.cat((torch.zeros_like(ds[:, :1]), ds.cumsum(1)), 1)
        return path, arc, times

    def _spatial(self, rows, points, pose, frame):
        if (points.ndim != 3 or points.shape[0] != len(rows) or points.shape[2] != 3
                or not 3 <= points.shape[1] <= self.size):
            raise ValueError(f"Expected [selected, 3..{self.size}, 3] waypoints (x, y, speed)")
        xy, speed = points[..., :2], points[..., 2]
        # Differentiate in the supplied frame before translating ego points.
        # Otherwise a large world offset contaminates short chords in float32.
        edge = xy.diff(dim=1)
        ds = torch.linalg.vector_norm(edge, dim=-1)
        if not (torch.isfinite(points).all() & torch.isfinite(ds).all() & (ds >= 0.1).all()
                & (ds <= 5.).all() & (speed >= 2).all() & (speed <= 35).all()):
            raise ValueError("Expected finite forward speeds 2..35 m/s and waypoint spacing 0.1..5 m")
        angle = torch.atan2(edge[..., 1], edge[..., 0])
        turn = wrap(angle.diff(dim=1))
        segment = torch.cat((angle[:, :1], angle[:, :1] + turn.cumsum(1)), 1)
        inner = 2 * turn / (ds[:, :-1] + ds[:, 1:])
        k = torch.cat((inner[:, :1], inner, inner[:, -1:]), 1)
        yaw = torch.cat((segment - 0.5 * k[:, :-1] * ds, segment[:, -1:] + 0.5 * k[:, -1:] * ds[:, -1:]), 1)
        ay, ax = self.limits(rows)
        peak_k = torch.maximum(k[:, :-1].abs(), k[:, 1:].abs())
        peak_v = torch.maximum(speed[:, :-1], speed[:, 1:])
        if not ((peak_k <= self.steer_bound[rows]).all() & (peak_v.square() * peak_k <= ay).all()
                & (speed.square().diff(dim=1).abs() <= 2 * ax * ds).all()):
            raise ValueError("Plan exceeds steering, lateral or longitudinal acceleration limits")
        arc = torch.cat((torch.zeros_like(ds[:, :1]), ds.cumsum(1)), 1)
        if frame == "ego":
            xy = pose[:, None, :2] + rotate(xy, pose[:, 2:3])
            yaw = yaw + pose[:, 2:3]
        path = torch.cat((xy, torch.stack((yaw, k, speed), -1)), -1)
        return path, arc

    @staticmethod
    def interpolate(path, arc, query):
        right = torch.searchsorted(arc, query.contiguous()).clamp(1, path.shape[1] - 1)
        left = right - 1
        t = (query - arc.gather(1, left)) / (arc.gather(1, right) - arc.gather(1, left)).clamp_min(1e-6)
        rows = torch.arange(len(path), device=path.device)[:, None]
        a, b = path[rows, left], path[rows, right]
        pose = torch.lerp(a[..., :4], b[..., :4], t[..., None])
        speed = torch.lerp(a[..., 4].square(), b[..., 4].square(), t).sqrt()
        return torch.cat((pose, speed[..., None]), -1)

    def sample(self, xy, offsets, steps):
        station = project(self.path, self.arc, xy)
        station = torch.minimum(station, self.arc[:, -1:])
        station = self.refresh(station, steps)
        current = self.interpolate(self.path, self.arc, station)[:, 0]
        elapsed = self.origin + (steps - self.issued)[:, None].to(self.path.dtype) * self.dt
        if self.has_spatial_input:
            # Legacy paths have no deadline. A slow vehicle still needs previews
            # ahead of its actual station after the nominal travel time elapses.
            spatial = (self.external & ~self.timed).nonzero().flatten()
            if spatial.numel():
                elapsed[spatial] = self.time_at_station(spatial, station[spatial])
            else:
                self.has_spatial_input = False
        end = self.times[:, -1:]
        query = elapsed + offsets
        ahead = self.at_time(self.path, self.times, query)
        mask = (query >= self.times[:, :1] - 1e-6) & (query <= end + 1e-6)
        return station, current, ahead, mask, (end - elapsed)[:, 0]

    @staticmethod
    def at_time(path, times, query):
        right = torch.searchsorted(times, torch.minimum(query, times[:, -1:])).clamp(1, path.shape[1] - 1)
        left = right - 1
        start = times.gather(1, left)
        duration = times.gather(1, right) - start
        t = ((query - start) / duration.clamp_min(1e-6)).clamp(0, 1)
        rows = torch.arange(len(path), device=path.device)[:, None]
        a, b = path[rows, left], path[rows, right]
        speed = torch.lerp(a[..., 4], b[..., 4], t)
        # Integrate linear-in-time speed, rather than treating time as distance.
        fraction = t * (a[..., 4] + speed) / (a[..., 4] + b[..., 4])
        return torch.cat((torch.lerp(a[..., :4], b[..., :4], fraction[..., None]), speed[..., None]), -1)
