import type { Frame } from "@engine/data";
import type { FrameClock } from "@engine/frames";
import type { FrameTransition } from "@engine/transition/transition";
import { interpolate } from "@engine/transition/interpolation";

const FIRST_STEP_MILLISECONDS = 45;
const SMOOTHING = 0.2;
const PAUSE_FACTOR = 4;

export class SmoothTransition implements FrameTransition {
    #start: Frame | undefined;
    #end: Frame | undefined;
    #startedAt = 0;
    #stepMilliseconds = FIRST_STEP_MILLISECONDS;
    #cancelNextFrame = () => {};

    constructor(
        private readonly show: (frame: Frame) => void,
        private readonly clock: FrameClock,
    ) {}

    moveTo(frame: Frame): void {
        const now = this.clock.now();
        this.#measureStepTime(now - this.#startedAt);
        this.#start = this.#end ?? frame;
        this.#end = frame;
        this.#startedAt = now;
        this.#cancelNextFrame();
        this.#showAt(now);
    }

    stop(): void {
        this.#cancelNextFrame();
    }

    #measureStepTime(sinceLastStep: number): void {
        const wasPaused = sinceLastStep > this.#stepMilliseconds * PAUSE_FACTOR;
        if (wasPaused) return;
        this.#stepMilliseconds += (sinceLastStep - this.#stepMilliseconds) * SMOOTHING;
    }

    #showAt(time: number): void {
        const { start, end } = this.#moving();
        const fraction = Math.min(1, Math.max(0, (time - this.#startedAt) / this.#stepMilliseconds));
        this.show(interpolate.frames(start, end, fraction));
        if (fraction < 1) this.#cancelNextFrame = this.clock.onNextFrame((next) => this.#showAt(next));
    }

    #moving(): { start: Frame; end: Frame } {
        if (this.#start === undefined || this.#end === undefined) throw new Error("Expected a frame to move to before the transition shows one.");
        return { start: this.#start, end: this.#end };
    }
}
