package cn.paperfly.workbench;

/**
 * Rust 原生弹簧物理引擎（libpaperfly_motion.so）的 JNI 桥接层。
 *
 * 动画每帧将所有窗口的弹簧状态打包进复用的 double[]（步长 3：[value, velocity, target]），
 * 一次性交由 Rust 批量计算；在本地 JVM 单元测试或原生库不可用时自动回退到数学等价的 Java 实现。
 */
final class NativeMotionBridge {
    static final int STRIDE = 3;
    private static final double OMEGA = 26.0;
    private static final double MAX_DT = 0.05;
    private static final double POS_EPS = 0.2;
    private static final double VEL_EPS = 3.0;
    private static final boolean NATIVE_READY;

    static {
        boolean loaded = false;
        try {
            System.loadLibrary("paperfly_motion");
            loaded = true;
        } catch (UnsatisfiedLinkError | SecurityException unavailable) {
            // JVM 单元测试环境或异常精简包下允许无缝回退至 Java 实现。
            loaded = false;
        }
        NATIVE_READY = loaded;
    }

    private NativeMotionBridge() {}

    static boolean isNativeReady() {
        return NATIVE_READY;
    }

    static boolean stepBatch(double dtSeconds, double[] state, int count) {
        if (count <= 0 || state == null || state.length < count * STRIDE) {
            return false;
        }
        if (NATIVE_READY) {
            return nativeStepSprings(dtSeconds, state, count);
        }
        return stepBatchJava(dtSeconds, state, count);
    }

    static boolean stepBatchJava(double dtSeconds, double[] state, int count) {
        if (count <= 0 || state == null || state.length < count * STRIDE) {
            return false;
        }
        double dt = Double.isFinite(dtSeconds) ? Math.max(0.0, Math.min(MAX_DT, dtSeconds)) : 0.0;
        double decay = Math.exp(-OMEGA * dt);
        boolean anyMoving = false;
        int limit = count * STRIDE;
        for (int i = 0; i < limit; i += STRIDE) {
            double value = state[i];
            double velocity = state[i + 1];
            double target = state[i + 2];
            if (value == target && velocity == 0.0) {
                continue;
            }
            double error = value - target;
            double temp = (velocity + OMEGA * error) * dt;
            double nextValue = target + (error + temp) * decay;
            double nextVelocity = (velocity - OMEGA * temp) * decay;
            if (Math.abs(nextValue - target) < POS_EPS && Math.abs(nextVelocity) < VEL_EPS) {
                state[i] = target;
                state[i + 1] = 0.0;
            } else {
                state[i] = nextValue;
                state[i + 1] = nextVelocity;
                anyMoving = true;
            }
        }
        return anyMoving;
    }

    private static native boolean nativeStepSprings(double dtSeconds, double[] state, int count);
}
