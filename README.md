const ilqr_mpc = b.dependency("ilqr_mpc", .{ .target = target, .optimize = optimize, });

exe.root_module.addImport("ilqr_mpc", ekf.module("ilqr_mpc"));
