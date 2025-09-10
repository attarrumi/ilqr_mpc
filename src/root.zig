// nmpc.zig - VERSI FINAL (iLQR terintegrasi, dukungan inversi matriks kecil)
const std = @import("std");

fn Vector(comptime Dim: usize, comptime T: type) type {
    return [Dim]T;
}

pub fn MPC(comptime NX: usize, comptime NU: usize, comptime N: usize, comptime T: type) type {
    return struct {
        const Self = @This();
        pub const State = Vector(NX, T);
        pub const Control = Vector(NU, T);
        pub const ControlSequence = [N]Control;
        pub const StateSequence = [N + 1]State;

        // Callbacks with context pointer
        dynamics: *const fn (?*anyopaque, State, Control) State,
        stage_cost: *const fn (?*anyopaque, State, Control, State, Control) T,
        terminal_cost: *const fn (?*anyopaque, State, State) T,
        // optional compute_gradient not used by iLQR but kept for compatibility
        compute_gradient: ?*const fn (?*anyopaque, ControlSequence, State, StateSequence, ControlSequence) ControlSequence = null,
        project: ?*const fn (?*anyopaque, ControlSequence) ControlSequence = null,

        // Parameters
        L: T,
        max_iter: usize,
        tol: T,
        ctx: ?*anyopaque = null,

        pub fn init(
            dynamics_fn: *const fn (?*anyopaque, State, Control) State,
            stage_cost_fn: *const fn (?*anyopaque, State, Control, State, Control) T,
            terminal_cost_fn: *const fn (?*anyopaque, State, State) T,
            lipschitz: T,
            max_iterations: usize,
            tolerance: T,
            project_fn: ?*const fn (?*anyopaque, ControlSequence) ControlSequence,
            context: ?*anyopaque,
        ) Self {
            return .{
                .dynamics = dynamics_fn,
                .stage_cost = stage_cost_fn,
                .terminal_cost = terminal_cost_fn,
                .L = lipschitz,
                .max_iter = max_iterations,
                .tol = tolerance,
                .project = project_fn,
                .ctx = context,
            };
        }

        pub fn predictStates(self: *const Self, x0: State, U: ControlSequence) StateSequence {
            var X: StateSequence = undefined;
            X[0] = x0;
            for (0..N) |k| {
                X[k + 1] = self.dynamics(self.ctx, X[k], U[k]);
            }
            return X;
        }

        pub fn computeCost(self: *const Self, U: ControlSequence, x0: State, X_ref: StateSequence, U_ref: ControlSequence) T {
            const X = self.predictStates(x0, U);
            var J: T = 0.0;
            for (0..N) |k| {
                J += self.stage_cost(self.ctx, X[k], U[k], X_ref[k], U_ref[k]);
            }
            J += self.terminal_cost(self.ctx, X[N], X_ref[N]);
            return J;
        }

        // ---------------------------
        // Small matrix inverse (Gauss-Jordan) for NU x NU
        // Returns null if singular
        fn invert_small_matrix(mat: [NU][NU]T) ?[NU][NU]T {
            var aug: [NU][NU * 2]T = undefined;
            // build augmented [A | I]
            for (0..NU) |i| {
                for (0..NU) |j| {
                    aug[i][j] = mat[i][j];
                }
                for (0..NU) |j| {
                    aug[i][NU + j] = if (i == j) 1.0 else 0.0;
                }
            }

            // Gauss-Jordan
            for (0..NU) |col| {
                // find pivot
                var pivot_row = col;
                var max_abs: T = @abs(aug[pivot_row][col]);
                for (col + 1..NU) |r| {
                    const val = @abs(aug[r][col]);
                    if (val > max_abs) {
                        max_abs = val;
                        pivot_row = r;
                    }
                }
                if (max_abs <= 0.0) return null;

                // swap if needed
                if (pivot_row != col) {
                    for (0..NU * 2) |c| {
                        const tmp = aug[col][c];
                        aug[col][c] = aug[pivot_row][c];
                        aug[pivot_row][c] = tmp;
                    }
                }

                // normalize pivot row
                const piv = aug[col][col];
                for (0..NU * 2) |c| aug[col][c] = aug[col][c] / piv;

                // eliminate other rows
                for (0..NU) |r| {
                    if (r == col) continue;
                    const factor = aug[r][col];
                    if (factor == 0.0) continue;
                    for (col..NU * 2) |c| {
                        aug[r][c] = aug[r][c] - factor * aug[col][c];
                    }
                }
            }

            var inv: [NU][NU]T = undefined;
            for (0..NU) |i| {
                for (0..NU) |j| inv[i][j] = aug[i][NU + j];
            }
            return inv;
        }

        // ---------------------------
        // Finite-difference linearize dynamics: returns (A, B)
        fn fd_linearize_dynamics(self: *const Self, x: State, u: Control, eps: T) struct {
            A: [NX][NX]T,
            B: [NX][NU]T,
        } {
            var A: [NX][NX]T = undefined;
            var B: [NX][NU]T = undefined;
            const f0 = self.dynamics(self.ctx, x, u);
            // A: derivative wrt x (columns)
            for (0..NX) |i| {
                var x_pert = x;
                x_pert[i] += eps;
                const f_pert = self.dynamics(self.ctx, x_pert, u);
                for (0..NX) |r| {
                    A[r][i] = (f_pert[r] - f0[r]) / eps;
                }
            }
            // B: derivative wrt u
            for (0..NU) |j| {
                var u_pert = u;
                u_pert[j] += eps;
                const f_pert = self.dynamics(self.ctx, x, u_pert);
                for (0..NX) |r| {
                    B[r][j] = (f_pert[r] - f0[r]) / eps;
                }
            }
            return .{ .A = A, .B = B };
        }

        // Finite-diff quadratization for stage cost
        fn fd_stage_cost_quadratize(self: *const Self, x: State, u: Control, x_ref: State, u_ref: Control, eps: T) struct {
            l0: T,
            lx: State,
            lu: Control,
            lxx: [NX][NX]T,
            luu: [NU][NU]T,
            lux: [NU][NX]T,
        } {
            const l0: T = self.stage_cost(self.ctx, x, u, x_ref, u_ref);
            var lx: State = undefined;
            var lu: Control = undefined;
            var lxx: [NX][NX]T = undefined;
            var luu: [NU][NU]T = undefined;
            var lux: [NU][NX]T = undefined;

            // first derivatives lx
            for (0..NX) |i| {
                var x_p = x;
                x_p[i] += eps;
                var x_m = x;
                x_m[i] -= eps;
                const lp = self.stage_cost(self.ctx, x_p, u, x_ref, u_ref);
                const lm = self.stage_cost(self.ctx, x_m, u, x_ref, u_ref);
                lx[i] = (lp - lm) / (2.0 * eps);
            }
            // lu
            for (0..NU) |j| {
                var u_p = u;
                u_p[j] += eps;
                var u_m = u;
                u_m[j] -= eps;
                const lp = self.stage_cost(self.ctx, x, u_p, x_ref, u_ref);
                const lm = self.stage_cost(self.ctx, x, u_m, x_ref, u_ref);
                lu[j] = (lp - lm) / (2.0 * eps);
            }

            // second derivatives (diagonal numeric approx)
            // lxx diagonal
            for (0..NX) |i| {
                var x_pp = x;
                x_pp[i] += eps;
                var x_mm = x;
                x_mm[i] -= eps;
                const lpp = self.stage_cost(self.ctx, x_pp, u, x_ref, u_ref);
                const lmm = self.stage_cost(self.ctx, x_mm, u, x_ref, u_ref);
                lxx[i][i] = (lpp - 2.0 * l0 + lmm) / (eps * eps);
            }
            // luu diagonal
            for (0..NU) |j| {
                var u_pp = u;
                u_pp[j] += eps;
                var u_mm = u;
                u_mm[j] -= eps;
                const lpp = self.stage_cost(self.ctx, x, u_pp, x_ref, u_ref);
                const lmm = self.stage_cost(self.ctx, x, u_mm, x_ref, u_ref);
                luu[j][j] = (lpp - 2.0 * l0 + lmm) / (eps * eps);
            }

            // cross terms lux
            for (0..NU) |j| {
                for (0..NX) |i| {
                    var u_p = u;
                    u_p[j] += eps;
                    var u_m = u;
                    u_m[j] -= eps;
                    var x_p = x;
                    x_p[i] += eps;
                    var x_m = x;
                    x_m[i] -= eps;
                    const f_pp = self.stage_cost(self.ctx, x_p, u_p, x_ref, u_ref);
                    const f_pm = self.stage_cost(self.ctx, x_p, u_m, x_ref, u_ref);
                    const f_mp = self.stage_cost(self.ctx, x_m, u_p, x_ref, u_ref);
                    const f_mm = self.stage_cost(self.ctx, x_m, u_m, x_ref, u_ref);
                    lux[j][i] = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps);
                }
            }

            return .{
                .l0 = l0,
                .lx = lx,
                .lu = lu,
                .lxx = lxx,
                .luu = luu,
                .lux = lux,
            };
        }

        // Terminal cost quadratize
        fn fd_terminal_quadratize(self: *const Self, x: State, x_ref: State, eps: T) struct {
            l0: T,
            lx: State,
            lxx: [NX][NX]T,
        } {
            const l0: T = self.terminal_cost(self.ctx, x, x_ref);
            var lx: State = undefined;
            var lxx: [NX][NX]T = undefined;

            for (0..NX) |i| {
                var x_p = x;
                x_p[i] += eps;
                var x_m = x;
                x_m[i] -= eps;
                const lp = self.terminal_cost(self.ctx, x_p, x_ref);
                const lm = self.terminal_cost(self.ctx, x_m, x_ref);
                lx[i] = (lp - lm) / (2.0 * eps);
            }
            for (0..NX) |i| {
                var x_pp = x;
                x_pp[i] += eps;
                var x_mm = x;
                x_mm[i] -= eps;
                const lpp = self.terminal_cost(self.ctx, x_pp, x_ref);
                const lmm = self.terminal_cost(self.ctx, x_mm, x_ref);
                lxx[i][i] = (lpp - 2.0 * l0 + lmm) / (eps * eps);
            }
            return .{
                .l0 = l0,
                .lx = lx,
                .lxx = lxx,
            };
        }

        // ---------------------------
        // iLQR optimizer
        pub fn optimizeILQR(
            self: *const Self,
            U_init: ControlSequence,
            x0: State,
            X_ref: StateSequence,
            U_ref: ControlSequence,
        ) ControlSequence {
            const max_ilqr_iter: usize = 12;
            const eps_fd: T = 1e-5;
            var reg: T = 1e-6;
            const reg_max: T = 1e3;
            const alpha_list = [_]T{ 1.0, 0.5, 0.25, 0.1, 0.05, 0.01 };

            var U: ControlSequence = U_init;
            var X: StateSequence = self.predictStates(x0, U);
            var best_cost = self.computeCost(U, x0, X_ref, U_ref);

            // gains containers
            var K: [N][NU][NX]T = undefined;
            var k_ff: [N]Control = undefined;

            for (0..max_ilqr_iter) |_| {
                // linearize along trajectory
                var A_seq: [N][NX][NX]T = undefined;
                var B_seq: [N][NX][NU]T = undefined;
                var lx_seq: [N]State = undefined;
                var lu_seq: [N]Control = undefined;
                var lxx_seq: [N][NX][NX]T = undefined;
                var luu_seq: [N][NU][NU]T = undefined;
                var lux_seq: [N][NU][NX]T = undefined;
                var l0_seq: [N]T = undefined;

                for (0..N) |k| {
                    const ab = self.fd_linearize_dynamics(X[k], U[k], eps_fd);
                    A_seq[k] = ab.A;
                    B_seq[k] = ab.B;

                    const sc = self.fd_stage_cost_quadratize(X[k], U[k], X_ref[k], U_ref[k], eps_fd);
                    l0_seq[k] = sc.l0;
                    lx_seq[k] = sc.lx;
                    lxx_seq[k] = sc.lxx;
                    lu_seq[k] = sc.lu;
                    luu_seq[k] = sc.luu;
                    lux_seq[k] = sc.lux;
                }
                const tc = self.fd_terminal_quadratize(X[N], X_ref[N], eps_fd);
                var Vx: State = tc.lx;
                var Vxx: [NX][NX]T = tc.lxx;

                var backward_ok = true;

                // backward pass
                // iterate k = N-1 ... 0
                var k_idx: isize = @as(isize, @intCast(N)) - 1;
                while (k_idx >= 0) : (k_idx -= 1) {
                    const k_u: usize = @intCast(k_idx);
                    const Ak = A_seq[k_u];
                    const Bk = B_seq[k_u];
                    const lx = lx_seq[k_u];
                    const lu = lu_seq[k_u];
                    const lxx = lxx_seq[k_u];
                    const luu = luu_seq[k_u];
                    const lux = lux_seq[k_u];

                    // Qx = lx + A^T Vx
                    var Qx: State = undefined;
                    for (0..NX) |i| {
                        var s: T = lx[i];
                        for (0..NX) |r| s += Ak[r][i] * Vx[r];
                        Qx[i] = s;
                    }
                    // Qu = lu + B^T Vx
                    var Qu: Control = undefined;
                    for (0..NU) |i| {
                        var s: T = lu[i];
                        for (0..NX) |r| s += Bk[r][i] * Vx[r];
                        Qu[i] = s;
                    }
                    // Qxx = lxx + A^T Vxx A
                    var Qxx: [NX][NX]T = undefined;
                    for (0..NX) |i| for (0..NX) |j| {
                        var s: T = lxx[i][j];
                        for (0..NX) |r| for (0..NX) |c| {
                            s += Ak[r][i] * Vxx[r][c] * Ak[c][j];
                        };
                        Qxx[i][j] = s;
                    };
                    // Quu = luu + B^T Vxx B (+ reg)
                    var Quu: [NU][NU]T = undefined;
                    for (0..NU) |i| for (0..NU) |j| {
                        var s: T = luu[i][j];
                        for (0..NX) |r| for (0..NX) |c| {
                            s += Bk[r][i] * Vxx[r][c] * Bk[c][j];
                        };
                        if (i == j) s += reg;
                        Quu[i][j] = s;
                    };
                    // Qux = lux + B^T Vxx A
                    var Qux: [NU][NX]T = undefined;
                    for (0..NU) |i| for (0..NX) |j| {
                        var s: T = lux[i][j];
                        for (0..NX) |r| for (0..NX) |c| {
                            s += Bk[r][i] * Vxx[r][c] * Ak[c][j];
                        };
                        Qux[i][j] = s;
                    };

                    // invert Quu
                    const Quu_inv_opt = invert_small_matrix(Quu);
                    if (Quu_inv_opt == null) {
                        backward_ok = false;
                        break;
                    }
                    const Quu_inv = Quu_inv_opt.?;
                    // compute feedforward k_ff = -Quu_inv * Qu
                    var k_local: Control = undefined;
                    for (0..NU) |i| {
                        var s: T = 0.0;
                        for (0..NU) |j| s += Quu_inv[i][j] * Qu[j];
                        k_local[i] = -s;
                    }
                    // compute feedback K = -Quu_inv * Qux
                    for (0..NU) |i| for (0..NX) |j| {
                        var s: T = 0.0;
                        for (0..NU) |r| s += Quu_inv[i][r] * Qux[r][j];
                        K[k_u][i][j] = -s;
                    };
                    k_ff[k_u] = k_local;

                    // update Vx, Vxx
                    // Vx = Qx + K^T * Quu * k + K^T * Qu + Qux^T * k
                    // For simplicity and small dims compute explicitly
                    var Vx_new: State = undefined;
                    for (0..NX) |i| Vx_new[i] = Qx[i];

                    // add Qux^T * k
                    for (0..NX) |i| {
                        var s_add: T = 0.0;
                        for (0..NU) |r| s_add += Qux[r][i] * k_local[r];
                        Vx_new[i] += s_add;
                    }
                    // K^T * Qu term
                    for (0..NX) |i| {
                        var s_add: T = 0.0;
                        for (0..NU) |r| {
                            var tmp: T = 0.0;
                            tmp += Qu[r];
                            s_add += K[k_u][r][i] * tmp;
                        }
                        Vx_new[i] += s_add;
                    }
                    // K^T * Quu * k term (small NU)
                    for (0..NX) |i| {
                        var s_add: T = 0.0;
                        for (0..NU) |r| for (0..NU) |c| {
                            s_add += K[k_u][r][i] * Quu[r][c] * k_local[c];
                        };
                        Vx_new[i] += s_add;
                    }

                    // Vxx = Qxx + K^T * Quu * K + K^T * Qux + Qux^T * K
                    var Vxx_new: [NX][NX]T = undefined;
                    for (0..NX) |i| for (0..NX) |j| {
                        var s: T = Qxx[i][j];
                        // K^T * Quu * K
                        for (0..NU) |r| for (0..NU) |c| {
                            s += K[k_u][r][i] * Quu[r][c] * K[k_u][c][j];
                        };
                        // K^T * Qux
                        for (0..NU) |r| s += K[k_u][r][i] * Qux[r][j];
                        // Qux^T * K
                        for (0..NU) |r| s += Qux[r][i] * K[k_u][r][j];
                        Vxx_new[i][j] = s;
                    };

                    Vx = Vx_new;
                    Vxx = Vxx_new;
                } // end backward

                if (!backward_ok) {
                    // increase regularization and retry
                    reg *= 10.0;
                    if (reg > reg_max) break;
                    continue;
                }

                // forward rollout with line search
                var found_better = false;
                var U_candidate: ControlSequence = undefined;
                var X_candidate: StateSequence = undefined;

                for (alpha_list) |alpha| {
                    X_candidate[0] = x0;
                    for (0..N) |k| {
                        // u = u_nominal + alpha*k_ff + K*(x_new - x_nominal)
                        var du: Control = undefined;
                        for (0..NU) |i| du[i] = k_ff[k][i] * alpha;
                        var dx: State = undefined;
                        for (0..NX) |i| dx[i] = X_candidate[k][i] - X[k][i];
                        for (0..NU) |i| {
                            var fb: T = 0.0;
                            for (0..NX) |j| fb += K[k][i][j] * dx[j];
                            U_candidate[k][i] = U[k][i] + du[i] + fb;
                        }
                        // projection (per-stage)
                        if (self.project) |proj| {
                            U_candidate = proj(self.ctx, U_candidate);
                        }
                        // dynamics roll
                        X_candidate[k + 1] = self.dynamics(self.ctx, X_candidate[k], U_candidate[k]);
                    }

                    const cost_candidate = self.computeCost(U_candidate, x0, X_ref, U_ref);
                    if (cost_candidate < best_cost) {
                        best_cost = cost_candidate;
                        U = U_candidate;
                        X = X_candidate;
                        found_better = true;
                        break;
                    }
                }

                if (!found_better) {
                    reg *= 10.0;
                    if (reg > reg_max) break;
                    continue;
                } else {
                    // reduce regularization gradually
                    reg = @max(reg * 0.1, 1e-12);
                }

                // stopping based on small cost change could be added here
            } // end iter

            return U;
        } // end optimizeILQR

        // keep optimizeFGM for compatibility but delegate to ILQR
        pub fn optimizeFGM(self: *const Self, U_init: ControlSequence, x0: State, X_ref: StateSequence, U_ref: ControlSequence) ControlSequence {
            return self.optimizeILQR(U_init, x0, X_ref, U_ref);
        }

        pub fn computeControl(self: *const Self, x0: State, X_ref: StateSequence, U_ref: ControlSequence, U_init: ControlSequence) Control {
            const U_opt = self.optimizeILQR(U_init, x0, X_ref, U_ref);
            return U_opt[0];
        }
    };
}
