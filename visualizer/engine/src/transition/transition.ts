import type { Frame } from "@engine/data";

/**
 * Shows the frames that the player moves to.
 */
export interface FrameTransition {
    /**
     * Starts moving from the shown frame to `frame`.
     */
    moveTo(frame: Frame): void;

    /**
     * Stops showing frames.
     */
    stop(): void;
}
