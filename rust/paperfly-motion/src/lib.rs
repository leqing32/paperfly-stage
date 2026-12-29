use jni::objects::{JClass, JDoubleArray, ReleaseMode};
use jni::sys::{jboolean, jdouble, jint, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;

/// 与 StageMotion.java 保持一致的临界阻尼弹簧参数。
const OMEGA: f64 = 26.0;
const MAX_DT: f64 = 0.05;
const POS_EPS: f64 = 0.2;
const VEL_EPS: f64 = 3.0;
/// 每个弹簧在紧凑数组中的槽位宽度：[value, velocity, target]。
const STRIDE: usize = 3;

/// 批量推进多个临界阻尼弹簧。
///
/// 使用紧凑数组 `[value0, vel0, target0, ...]` 一次跨 JNI 边界完成全部窗口的物理步进，
/// 减少主线程逐个调用开销并避免产生临时对象。
/// 若任意弹簧仍在运动则返回 `true`。
pub fn step_springs_batch(dt_seconds: f64, state: &mut [f64], count: usize) -> bool {
    let required = match count.checked_mul(STRIDE) {
        Some(n) if count > 0 && state.len() >= n => n,
        _ => return false,
    };

    let dt = if dt_seconds.is_finite() {
        dt_seconds.clamp(0.0, MAX_DT)
    } else {
        0.0
    };
    let decay = (-OMEGA * dt).exp();
    let mut any_moving = false;

    for chunk in state[..required].chunks_exact_mut(STRIDE) {
        let value = chunk[0];
        let velocity = chunk[1];
        let target = chunk[2];

        // 已经完全静止的弹簧直接跳过，避免无意义浮点运算。
        if value == target && velocity == 0.0 {
            continue;
        }

        let error = value - target;
        let temp = (velocity + OMEGA * error) * dt;
        let next_value = target + (error + temp) * decay;
        let next_velocity = (velocity - OMEGA * temp) * decay;

        if (next_value - target).abs() < POS_EPS && next_velocity.abs() < VEL_EPS {
            chunk[0] = target;
            chunk[1] = 0.0;
        } else {
            chunk[0] = next_value;
            chunk[1] = next_velocity;
            any_moving = true;
        }
    }

    any_moving
}

/// JNI 入口：`NativeMotionBridge.nativeStepSprings(dt, state, count)`。
///
/// # Safety
/// 由 JVM 按 `NativeMotionBridge` 的原生方法签名调用，所有异常与越界均在函数内安全拦截。
#[no_mangle]
pub extern "system" fn Java_cn_paperfly_workbench_NativeMotionBridge_nativeStepSprings(
    mut env: JNIEnv,
    _class: JClass,
    dt: jdouble,
    state: JDoubleArray,
    count: jint,
) -> jboolean {
    if count <= 0 || state.is_null() {
        return JNI_FALSE;
    }
    let count_usize = count as usize;

    // 借用 JVM double[] 底层缓冲并在结束时写回，异常路径不向 JVM 抛未捕获 panic。
    let mut elements = match unsafe { env.get_array_elements(&state, ReleaseMode::CopyBack) } {
        Ok(elems) => elems,
        Err(_) => return JNI_FALSE,
    };

    let moving = step_springs_batch(dt, &mut elements, count_usize);
    if moving {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_spring_stays_idle() {
        let mut state = [145.0, 0.0, 145.0];
        assert!(!step_springs_batch(0.016, &mut state, 1));
        assert_eq!(state, [145.0, 0.0, 145.0]);
    }

    #[test]
    fn converges_monotonically_at_120hz() {
        let mut state = [400.0, 0.0, 1800.0];
        let mut prev = state[0];
        let mut frames = 0usize;
        while step_springs_batch(1.0 / 120.0, &mut state, 1) && frames < 150 {
            assert!(state[0] >= prev);
            assert!(state[0] <= 1800.0);
            prev = state[0];
            frames += 1;
        }
        assert!(frames > 20 && frames < 100);
        assert_eq!(state[0], 1800.0);
        assert_eq!(state[1], 0.0);
    }

    #[test]
    fn retarget_preserves_position_and_velocity() {
        let mut state = [0.0, 0.0, 1000.0];
        for _ in 0..7 {
            step_springs_batch(1.0 / 60.0, &mut state, 1);
        }
        let pos = state[0];
        let vel = state[1];
        // 仅修改 target，保留当前位置与速度。
        state[2] = 0.0;
        assert_eq!(state[0], pos);
        assert_eq!(state[1], vel);
        for _ in 0..90 {
            step_springs_batch(1.0 / 60.0, &mut state, 1);
        }
        assert_eq!(state[0], 0.0);
        assert_eq!(state[1], 0.0);
    }

    #[test]
    fn clamps_negative_non_finite_and_large_dt() {
        let mut neg = [0.0, 0.0, 100.0];
        assert!(step_springs_batch(-0.02, &mut neg, 1));
        assert_eq!(neg[0], 0.0);
        assert_eq!(neg[1], 0.0);

        let mut nan = [0.0, 0.0, 100.0];
        assert!(step_springs_batch(f64::NAN, &mut nan, 1));
        assert_eq!(nan[0], 0.0);
        assert_eq!(nan[1], 0.0);

        let mut large = [0.0, 0.0, 1200.0];
        let mut clamped = [0.0, 0.0, 1200.0];
        assert_eq!(
            step_springs_batch(0.15, &mut large, 1),
            step_springs_batch(MAX_DT, &mut clamped, 1)
        );
        assert_eq!(large, clamped);
    }

    #[test]
    fn handles_mixed_batch_and_invalid_bounds() {
        let mut state = [
            100.0, 0.0, 100.0, // 静止
            0.0, 0.0, 800.0,   // 运动中
            50.0, 0.0, 50.0,   // 静止
        ];
        assert!(step_springs_batch(1.0 / 120.0, &mut state, 3));
        assert_eq!(state[0], 100.0);
        assert!(state[3] > 0.0 && state[3] < 800.0);
        assert_eq!(state[6], 50.0);

        // 越界或空数量安全返回 false。
        assert!(!step_springs_batch(0.016, &mut state, 0));
        assert!(!step_springs_batch(0.016, &mut state, 4));
    }
}
