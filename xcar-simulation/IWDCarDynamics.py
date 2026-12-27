import torch
import torch.nn as nn


class IWDCarDynamics(nn.Module):
    def __init__(
        self, u, p_body, p_tyre, differentiable=False, disturbance=None,
        drivetrain="iwd", *, chassis=None, road_z=None, road_z_dot=None,
        external_loads=None, parameter_offsets=None,
    ):
        """
        u: [batch_size, 9], front axle center steer angle [rad], four signed
            wheel torques [N m], four active forces [N, positive up on the body].
            Wheel quantities use FR, FL, RR, RL throughout. The legacy 5-column
            command (steer angle and four wheel speeds in m/s) uses the planar model.
        p_body: [batch_size, 8], (lf, lr, total_mass, h, g, Iz, track, wheel_radius).
        chassis: batched 14-DOF tensors prepared by the environment.
            Standalone calls without chassis use the XCar preset.
        p_tyre: [batch_size, 4], (B, C, D, E) for the Pacejka curve. If chassis
            supplies a separate lateral curve, B, C and E are the longitudinal
            coefficients and D is the common nominal friction coefficient.
        road_z, road_z_dot: optional [batch_size, 4] road height and vertical
            speed for the 14-DOF model. Both default to zero.
        external_loads: [N, 4] body-frame Fy, Mz, Mx, My in N and N m.
        parameter_offsets: [N, 6] left/right friction offsets, relative Bx/By
            changes, height offset in m and sprung mass offset in kg.
        """
        super().__init__()
        if u.ndim != 2 or u.shape[1] not in (5, 9):
            raise ValueError("u must have shape [batch_size, 9] or legacy shape [batch_size, 5]")
        self.num_states = 24 if u.shape[1] == 9 else 6
        if self.num_states == 24 and chassis is None:
            from vehicle_parameters import standalone_parameters

            p_body, chassis = standalone_parameters(p_body)
        for name, value in (("u", u), ("p_body", p_body), ("p_tyre", p_tyre)):
            if differentiable:
                self.register_parameter(name, nn.Parameter(value))
            else:
                self.register_buffer(name, value, persistent=False)
        self.register_buffer("disturbance", disturbance, persistent=False)
        self.drivetrain = drivetrain
        if self.num_states == 24:
            for name, value in chassis.items():
                self.register_buffer(name, value, persistent=False)
            self.register_buffer("road_z", road_z, persistent=False)
            self.register_buffer("road_z_dot", road_z_dot, persistent=False)
            self.register_buffer("external_loads", external_loads, persistent=False)
            self.register_buffer("parameter_offsets", parameter_offsets, persistent=False)

    def compute_extended_state(self, s):
        """Return the 56 planar diagnostics, followed by 18 additional state
        derivatives and four suspension forces in 14-DOF mode.
        """
        return self._evaluate(s, extended=True)

    def _evaluate(self, s, extended):
        if s.shape != (self.u.shape[0], self.num_states):
            raise ValueError(f"s must have shape [{self.u.shape[0]}, {self.num_states}]")
        if self.num_states == 24:
            return self._compute_14dof(s, extended)
        planar = self._compute_planar_state(s)
        return planar if extended else planar[:, :6]

    def _compute_14dof(self, s, extended):
        psi, vx, vy, yaw_rate = s[:, 2:6].unbind(1)
        z, roll, pitch, z_rate, roll_rate, pitch_rate = s[:, 6:12].unbind(1)
        zu, zu_rate, omega = s[:, 12:24].split(4, dim=1)
        delta = self.u[:, 0]
        torque = self.u[:, 1:5]
        active_force = self.u[:, 5:9]
        if self.drivetrain == "rwd":
            torque = torch.cat((torch.zeros_like(torque[:, :2]), torque[:, 2:]), dim=1)

        lf, lr, mass, height, gravity, inertia_z, track, radius = self.p_body.unbind(1)
        radius = radius[:, None]
        if self.parameter_offsets is not None:
            mass = mass + self.parameter_offsets[:, 5]
        sprung_mass = mass - self.unsprung_mass.sum(dim=1)
        wheelbase = lf + lr
        front_track = track if self.front_track is None else self.front_track
        rear_track = track if self.rear_track is None else self.rear_track
        half_front_track, half_rear_track = front_track / 2, rear_track / 2
        roll_height = height if self.roll_height is None else self.roll_height
        pitch_height = height if self.pitch_height is None else self.pitch_height
        if self.parameter_offsets is not None:
            roll_height = roll_height + self.parameter_offsets[:, 4]
            pitch_height = pitch_height + self.parameter_offsets[:, 4]
        corner_x = torch.stack((lf, lf, -lr, -lr), dim=1)
        corner_y = torch.stack((-half_front_track, half_front_track, -half_rear_track, half_rear_track), dim=1)

        # Vertical coordinates are displacements from static equilibrium.
        corner_z = z[:, None] + corner_y * roll[:, None] - corner_x * pitch[:, None]
        corner_z_rate = z_rate[:, None] + corner_y * roll_rate[:, None] - corner_x * pitch_rate[:, None]
        compression = zu - corner_z
        arb_front = self.anti_roll_rate[:, 0] * (compression[:, 0] - compression[:, 1]) / front_track.square()
        arb_rear = self.anti_roll_rate[:, 1] * (compression[:, 2] - compression[:, 3]) / rear_track.square()
        anti_roll_force = torch.stack((arb_front, -arb_front, arb_rear, -arb_rear), dim=1)
        suspension_force = (
            self.spring_rate * compression + self.damper_rate * (zu_rate - corner_z_rate)
            + anti_roll_force + active_force
        )

        static_sprung_front = sprung_mass * gravity * lr / (2 * wheelbase)
        static_sprung_rear = sprung_mass * gravity * lf / (2 * wheelbase)
        fz_static = torch.stack(
            (static_sprung_front, static_sprung_front, static_sprung_rear, static_sprung_rear), dim=1,
        )
        fz_static = fz_static + self.unsprung_mass * gravity[:, None]
        road_z = 0.0 if self.road_z is None else self.road_z
        road_z_rate = 0.0 if self.road_z_dot is None else self.road_z_dot
        tyre_compression = road_z - zu
        if self.external_loads is not None:
            wind, yaw_ext, roll_ext, pitch_ext = self.external_loads.unbind(1)
            # Equivalent contact compression. The four load increments sum to
            # zero and their support moments balance the applied Mx and My.
            front_transfer = roll_ext * lr / (wheelbase * front_track)
            rear_transfer = roll_ext * lf / (wheelbase * rear_track)
            pitch_transfer = pitch_ext / (2 * wheelbase)
            load_shift = torch.stack((
                pitch_transfer + front_transfer, pitch_transfer - front_transfer,
                -pitch_transfer + rear_transfer, -pitch_transfer - rear_transfer,
            ), dim=1)
            tyre_compression = tyre_compression + load_shift / self.tyre_vertical_rate
        fz_dynamic = (
            self.tyre_vertical_rate * tyre_compression + self.tyre_vertical_damping * (road_z_rate - zu_rate)
        )
        fz = (fz_static + fz_dynamic).clamp_min(0)

        # Ackermann geometry from the commanded axle angle, in FR, FL, RR, RL order.
        sin_delta = wheelbase * torch.sin(delta)
        cos_delta = wheelbase * torch.cos(delta)
        steer_offset = half_front_track * torch.sin(delta)
        delta_fr = torch.atan2(sin_delta, cos_delta + steer_offset)
        delta_fl = torch.atan2(sin_delta, cos_delta - steer_offset)
        zero_steer = torch.zeros_like(delta)
        wheel_delta = torch.stack((delta_fr, delta_fl, zero_steer, zero_steer), dim=1)
        cos_steer, sin_steer = torch.cos(wheel_delta), torch.sin(wheel_delta)
        cos_yaw, sin_yaw = torch.cos(psi), torch.sin(psi)
        vx_body = cos_yaw * vx + sin_yaw * vy
        vy_body = -sin_yaw * vx + cos_yaw * vy
        vx_corner = vx_body[:, None] - corner_y * yaw_rate[:, None]
        vy_corner = vy_body[:, None] + corner_x * yaw_rate[:, None]
        vx_wheel = cos_steer * vx_corner + sin_steer * vy_corner
        vy_wheel = -sin_steer * vx_corner + cos_steer * vy_corner

        slip_den = torch.sqrt(vx_wheel.square() + self.slip_speed[:, None].square())
        sx = (vx_wheel - radius * omega) / slip_den
        sy = vy_wheel / slip_den
        b, c, d, e = self.p_tyre.unsqueeze(2).unbind(1)
        if self.parameter_offsets is not None:
            mu_l, mu_r, bx_ratio, by_ratio = self.parameter_offsets[:, :4].unbind(1)
            d = d + torch.stack((mu_r, mu_l, mu_r, mu_l), dim=1)
            sx_curve = sx * (1 + bx_ratio[:, None])
            sy_curve = sy * (1 + by_ratio[:, None])
        else:
            sx_curve, sy_curve = sx, sy
        load_scale = 1 - self.load_sensitivity[:, None] * torch.tanh((fz - fz_static) / fz_static)
        if self.lateral_tyre is None:
            # The radial combined-slip force points against contact patch slip.
            slip_eps = max(1e-6, torch.finfo(sx.dtype).eps)
            slip_norm = torch.sqrt(sx_curve.square() + sy_curve.square() + slip_eps**2)
            mu_per_slip = d * load_scale * self._pacejka(b * slip_norm, c, e) / slip_norm
            mux, muy = -sx_curve * mu_per_slip, -sy_curve * mu_per_slip
        else:
            # Separate longitudinal/lateral curves, with combined-slip cosine weights.
            by, cy, ey = self.lateral_tyre.split(1, dim=1)
            if self.parameter_offsets is not None:
                by = by * (1 + by_ratio[:, None])
            b_xa, c_xa = self.longitudinal_coupling.split(1, dim=1)
            b_yk, c_yk = self.lateral_coupling.split(1, dim=1)
            slip_angle = -torch.atan(vy_wheel / torch.sqrt(vx_wheel.square() + self.lateral_slip_speed[:, None].square()))
            gx = torch.cos(c_xa * torch.atan(b_xa * slip_angle))
            gy = torch.cos(c_yk * torch.atan(b_yk * sx))
            mux = -d * load_scale * gx * self._pacejka(b * sx_curve, c, e)
            muy = d * load_scale * gy * self._pacejka(by * slip_angle, cy, ey)
        fx_wheel, fy_wheel = fz * mux, fz * muy
        fx = cos_steer * fx_wheel - sin_steer * fy_wheel
        fy = sin_steer * fx_wheel + cos_steer * fy_wheel
        if self.disturbance is not None:
            fx = fx + self.disturbance[:, :4]
            fy = fy + self.disturbance[:, 4:]

        fx_total, fy_total = fx.sum(1), fy.sum(1)
        drag = 0.5 * self.air_density * self.drag_area * vx_body * torch.sqrt(vx_body.square() + 1e-4)
        ax, ay = (fx_total - drag) / mass, fy_total / mass
        sprung_weight = sprung_mass * gravity
        roll_moment = (corner_y * suspension_force).sum(1) + roll_height * (fy_total + sprung_weight * torch.sin(roll))
        pitch_moment = -(corner_x * suspension_force).sum(1) + pitch_height * (-fx_total + sprung_weight * torch.sin(pitch))
        yaw_moment = (corner_x * fy - corner_y * fx).sum(1)
        if self.external_loads is not None:
            # Wind acts at the CG. Its moments are independent policy inputs.
            ay = ay + wind / mass
            yaw_moment = yaw_moment + yaw_ext
            roll_moment = roll_moment + roll_ext
            pitch_moment = pitch_moment + pitch_ext
        body_dot = torch.stack((
            vx, vy, yaw_rate, cos_yaw * ax - sin_yaw * ay, sin_yaw * ax + cos_yaw * ay,
            yaw_moment / inertia_z, z_rate, roll_rate, pitch_rate, suspension_force.sum(1) / sprung_mass,
            roll_moment / self.roll_inertia, pitch_moment / self.pitch_inertia,
        ), dim=1)
        zu_accel = (fz - fz_static - suspension_force) / self.unsprung_mass
        rolling_torque = self.rolling_resistance[:, None] * fz * radius * torch.tanh(omega / self.rolling_speed[:, None])
        omega_dot = (torque - radius * fx_wheel - rolling_torque) / self.wheel_inertia[:, None]
        state_dot = torch.cat((body_dot, zu_rate, zu_accel, omega_dot), dim=1)
        if not extended:
            return state_dot

        speed = torch.linalg.vector_norm(torch.stack((vx, vy), dim=1), dim=1)
        beta = torch.atan2(vy_body, torch.where(speed == 0, 1.0, vx_body))
        slip = torch.linalg.vector_norm(torch.stack((sx, sy), dim=2), dim=2)
        alpha = torch.atan2(sy, torch.where(slip == 0, 1.0, sx))
        mu = torch.linalg.vector_norm(torch.stack((mux, muy), dim=2), dim=2)
        return torch.cat((
            state_dot[:, :6], speed[:, None], beta[:, None], vx_wheel, vy_wheel,
            sx, sy, slip, mu, alpha, mux, muy, fz, fx, fy,
            state_dot[:, 6:], suspension_force,
        ), dim=1)

    @staticmethod
    def _pacejka(b_slip, c, e):
        return torch.sin(c * torch.atan(b_slip - e * (b_slip - torch.atan(b_slip))))

    def _compute_planar_state(self, s):
        """
        s: [batch_size, 6] - (x, y, psi, vx, vy, psid)
        Returns: Extended state including velocities, forces, and accelerations
        """
        # Decoding state and parameters
        x, y, psi = s[:, 0], s[:, 1], s[:, 2]
        vx, vy, psid = s[:, 3], s[:, 4], s[:, 5]
        
        delta = self.u[:, 0]
        omega_fr = self.u[:, 1]
        omega_fl = self.u[:, 2] 
        omega_rr = self.u[:, 3]
        omega_rl = self.u[:, 4]
        
        lf = self.p_body[:, 0]
        lr = self.p_body[:, 1]
        m = self.p_body[:, 2]
        h = self.p_body[:, 3]
        g = self.p_body[:, 4]
        Iz = self.p_body[:, 5]
        T = self.p_body[:, 6]

        B = self.p_tyre[:, 0]
        C = self.p_tyre[:, 1]
        D = self.p_tyre[:, 2]
        E = self.p_tyre[:, 3]

        eps = 1e-8

        # Transform velocities from world to body frame [batch_size]
        c_psi = torch.cos(psi)
        s_psi = torch.sin(psi)
        vx_body = c_psi * vx + s_psi * vy
        vy_body = -s_psi * vx + c_psi * vy

        # Calculate vehicle states
        v = torch.hypot(vx_body, vy_body)
        beta = torch.atan2(vy, vx + eps) - psi
        beta = torch.atan2(torch.sin(beta), torch.cos(beta))

        # Wheel positions relative to CoG [batch_size, 4]
        corner_x = torch.stack([lf, lf, -lr, -lr], dim=1)  # fr, fl, rr, rl
        corner_y = torch.stack([-T/2, T/2, -T/2, T/2], dim=1)  # fr, fl, rr, rl

        # Wheel velocities [batch_size, 2, 4]
        v_base = torch.stack([
            vx_body.unsqueeze(1).expand(-1, 4),
            vy_body.unsqueeze(1).expand(-1, 4)
        ], dim=1)

        delta_v = torch.stack([-corner_y, corner_x], dim=1) * psid.unsqueeze(1).unsqueeze(2)
        v_wheel = v_base + delta_v

        # Apply steering to front wheels [batch_size, 2, 2]
        c_delta = torch.cos(delta)
        s_delta = torch.sin(delta)
        R_steer = torch.stack([
            torch.stack([c_delta, s_delta], dim=1),
            torch.stack([-s_delta, c_delta], dim=1)
        ], dim=1)
        
        # Transform front wheel velocities [batch_size, 2, 4]
        v_wheel_local = v_wheel.clone()
        v_wheel_local[:, :, :2] = torch.bmm(R_steer, v_wheel[:, :, :2])

        # Reset front wheel velocities when drivetrain is "rwd"
        if self.drivetrain == "rwd":
            omega_fr = v_wheel_local[:, 0, 0]
            omega_fl = v_wheel_local[:, 0, 1]
        
        # Wheel angular velocities [batch_size, 4]
        omega = torch.stack([omega_fr, omega_fl, omega_rr, omega_rl], dim=1)
        
        # Calculate slip ratios [batch_size, 4]
        vx_local = v_wheel_local[:, 0, :]  # [batch_size, 4]
        vy_local = v_wheel_local[:, 1, :]  # [batch_size, 4]
        
        sx = (vx_local - omega) / (torch.abs(omega) + eps)
        sy = vy_local / (torch.abs(omega) + eps)
        
        # Combined slip
        slip = torch.hypot(sx, sy)
        
        # Pacejka magic formula [batch_size, 4]
        mu = D.unsqueeze(1) * torch.sin(
            C.unsqueeze(1) * torch.atan(
                B.unsqueeze(1) * slip - E.unsqueeze(1) * (B.unsqueeze(1) * slip - torch.atan(B.unsqueeze(1) * slip))
            )
        )

        # Slip angles [batch_size, 4]
        alpha = torch.atan2(sy, sx + eps)

        # Friction components [batch_size, 4]
        mux = -torch.cos(alpha) * mu
        muy = -torch.sin(alpha) * mu
        
        # Load transfer
        G = m * g
        l = lf + lr
        
        # Longitudinal load transfer [batch_size]
        fz_front = (lr * G - h * G * mux[:, 2:].mean(dim=1)) / (
            l + h * (mux[:, :2].mean(dim=1) * c_delta - muy[:, :2].mean(dim=1) * s_delta - mux[:, 2:].mean(dim=1))
        )
        fz_rear = G - fz_front

        # Individual wheel loads [batch_size, 4]
        fz = torch.cat([
            fz_front.unsqueeze(1).expand(-1, 2) / 2,
            fz_rear.unsqueeze(1).expand(-1, 2) / 2
        ], dim=1)
        
        # Tire forces in wheel frame [batch_size, 4]
        fx_local = mux * fz
        fy_local = muy * fz
        
        # Transform forces to body frame
        fx = fx_local.clone()
        fy = fy_local.clone()
        fx[:, :2] = fx_local[:, :2] * c_delta.unsqueeze(1) - fy_local[:, :2] * s_delta.unsqueeze(1)
        fy[:, :2] = fx_local[:, :2] * s_delta.unsqueeze(1) + fy_local[:, :2] * c_delta.unsqueeze(1)
        
        if self.disturbance is not None:
            fx = fx + self.disturbance[:, :4]
            fy = fy + self.disturbance[:, 4:]
        
        # Body accelerations [batch_size]
        ax = torch.sum(fx, dim=1) / m  # Longitudinal acceleration from forces
        ay = torch.sum(fy, dim=1) / m  # Update lateral acceleration with force contribution
        
        # Yaw acceleration [batch_size]
        yaw_moment = (fy[:, :2].sum(dim=1) * lf) - (fy[:, 2:].sum(dim=1) * lr) + \
                    (fx[:, [0,2]].sum(dim=1) * (T/2)) - (fx[:, [1,3]].sum(dim=1) * (T/2))
        psid_dot = yaw_moment / Iz
       
        # Transform accelerations back to world frame [batch_size]
        ax_world = c_psi * ax - s_psi * ay
        ay_world = s_psi * ax + c_psi * ay

        # Combine all extended states
        extended_states = [
            vx, vy, psid,  # Original velocities [3]
            ax_world, ay_world, psid_dot,  # Accelerations [3]
            v, beta,  # Vehicle states [2]
            v_wheel_local[:, 0, :], v_wheel_local[:, 1, :],  # Wheel velocities [8]
            sx, sy, slip,  # Slip ratios [12]
            mu, alpha,  # Friction states [8]
            mux, muy,  # Friction components [8]
            fz, fx, fy  # Forces [12]
        ]

        return torch.cat([t.unsqueeze(1) if t.dim() == 1 else t for t in extended_states], 1)
    
    def forward(self, t, s):
        """Return time derivatives for an ODE solver.

        The 24-state order is (x, y, yaw, vx_world, vy_world, yaw_rate, z, roll,
        pitch, z_rate, roll_rate, pitch_rate), followed by four unsprung heights,
        four unsprung vertical speeds, and four wheel angular speeds [rad/s].
        Body and wheel vertical coordinates are relative to static equilibrium.
        """
        return self._evaluate(s, extended=False)
