import type { Frame } from "@engine/data";
import { type FrameClock, screenFrames } from "@engine/frames";
import { SmoothTransition } from "@engine/transition/smooth";
import type { FrameTransition } from "@engine/transition/transition";

export type { FrameTransition } from "@engine/transition/transition";

/**
 * Decides how the player moves from one frame to the next.
 */
export const transition = {
    /**
     * Shows each frame at once.
     */
    instant(show: (frame: Frame) => void): FrameTransition {
        return { moveTo: show, stop: () => {} };
    },

    /**
     * Moves every point of the renderings from the shown frame to the next frame, over about as
     * long as the time between the last frames. `clock` defaults to the frames the browser paints.
     */
    smooth(show: (frame: Frame) => void, { clock = screenFrames }: { clock?: FrameClock } = {}): FrameTransition {
        return new SmoothTransition(show, clock);
    },
};
