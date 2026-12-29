package cn.paperfly.workbench;

import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public final class NativeMotionBridgeTest {
    @Test public void batchFallbackMatchesStageMotionExactlyAcrossIntervalsAndRetarget() {
        StageMotion[] springs = new StageMotion[]{
                new StageMotion(600),
                new StageMotion(0),
                new StageMotion(35)
        };
        springs[0].target(40);
        springs[1].target(1200);
        double[] batch = new double[]{
                600, 0, 40,
                0, 0, 1200,
                35, 0, 35
        };

        StageMotion.Frame frame = new StageMotion.Frame();
        double[] intervals = {0, 1.0 / 120, 1.0 / 120, 1.0 / 90, 1.0 / 60, -0.01, 0.15, 0.05};
        for (int i = 0; i < 120; i++) {
            if (i == 5) {
                springs[0].target(600);
                batch[2] = 600;
                springs[1].target(springs[1].value);
                batch[5] = batch[3];
            }
            double dt = intervals[i % intervals.length];
            frame.prepare(dt);
            boolean scalarMoving = false;
            for (StageMotion s : springs) {
                scalarMoving |= s.step(frame);
            }
            boolean batchMoving = NativeMotionBridge.stepBatch(dt, batch, springs.length);
            assertEquals(scalarMoving, batchMoving);
            for (int j = 0; j < springs.length; j++) {
                int base = j * NativeMotionBridge.STRIDE;
                assertEquals(springs[j].value, batch[base], 0.0);
                assertEquals(springs[j].velocity, batch[base + 1], 0.0);
            }
        }
        assertFalse(NativeMotionBridge.stepBatch(1.0 / 120, batch, springs.length));
    }

    @Test public void rejectsInvalidCountsAndShortBuffersSafely() {
        double[] buf = new double[]{0, 0, 100};
        assertFalse(NativeMotionBridge.stepBatch(0.016, buf, 0));
        assertFalse(NativeMotionBridge.stepBatch(0.016, buf, -1));
        assertFalse(NativeMotionBridge.stepBatch(0.016, buf, 2));
        assertFalse(NativeMotionBridge.stepBatch(0.016, null, 1));
        assertTrue(NativeMotionBridge.stepBatch(Double.NaN, buf, 1));
        assertEquals(0.0, buf[0], 0.0);
    }
}
