import type { Frame } from "@engine";
import { interpolateFrames } from "@/docsmap/interpolation";

const FIRST_STEP_MILLISECONDS = 45;
const SMOOTHING = 0.2;
const PAUSE_FACTOR = 4;
const EMPTY_FRAME: Frame = { step: 0, renderings: [], info: [], samples: [] };

/**
 * Moves from the frame of the previous planner step to the frame of the latest one, over the
 * time that steps usually take to arrive.
 */
export class FramePlayback {
    #start: Frame = EMPTY_FRAME;
    #end: Frame = EMPTY_FRAME;
    #startedAt = 0;
    #stepMilliseconds = FIRST_STEP_MILLISECONDS;
    #animationFrame = 0;

    constructor(private readonly show: (frame: Frame) => void) {}

    /**
     * Starts moving from the latest frame to `frame`.
     */
    play(frame: Frame): void {
        const now = performance.now();
        this.#measureStepTime(now - this.#startedAt);
        this.#start = this.#end;
        this.#end = frame;
        this.#startedAt = now;
        cancelAnimationFrame(this.#animationFrame);
        this.#showAt(now);
    }

    stop(): void {
        cancelAnimationFrame(this.#animationFrame);
        this.#start = EMPTY_FRAME;
        this.#end = EMPTY_FRAME;
    }

    #measureStepTime(sinceLastStep: number): void {
        const wasPaused = sinceLastStep > this.#stepMilliseconds * PAUSE_FACTOR;
        if (wasPaused) return;
        this.#stepMilliseconds += (sinceLastStep - this.#stepMilliseconds) * SMOOTHING;
    }

    #showAt(time: number): void {
        const fraction = Math.min(1, Math.max(0, (time - this.#startedAt) / this.#stepMilliseconds));
        this.show(interpolateFrames(this.#start, this.#end, fraction));
        if (fraction < 1) this.#animationFrame = requestAnimationFrame((next) => this.#showAt(next));
    }
}
