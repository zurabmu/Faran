import type { Frame } from "@engine/data";
import type { FrameClock } from "@engine/frames";
import type { FrameTransition } from "@engine/transition/transition";
import { interpolate } from "@engine/transition/interpolation";

const SMOOTHING = 0.2;
const PAUSE_FACTOR = 4;

export class SmoothTransition implements FrameTransition {
    #start: Frame | undefined;
    #end: Frame | undefined;
    #startedAt = 0;
    #moveMilliseconds: number;
    #cancelNextFrame = () => {};
    private readonly show: (frame: Frame) => void;
    private readonly clock: FrameClock;

    constructor({ show, clock, firstMoveMilliseconds }: { show: (frame: Frame) => void; clock: FrameClock; firstMoveMilliseconds: number }) {
        this.show = show;
        this.clock = clock;
        this.#moveMilliseconds = firstMoveMilliseconds;
    }

    moveTo(frame: Frame): void {
        const now = this.clock.now();
        const hasShownFrame = this.#end !== undefined;
        if (hasShownFrame) this.#measureMoveTime(now - this.#startedAt);
        this.#start = this.#end ?? frame;
        this.#end = frame;
        this.#startedAt = now;
        this.#cancelNextFrame();
        this.#showAt(now);
    }

    stop(): void {
        this.#cancelNextFrame();
    }

    #measureMoveTime(sinceLastMove: number): void {
        const wasPaused = sinceLastMove > this.#moveMilliseconds * PAUSE_FACTOR;
        if (wasPaused) return;
        this.#moveMilliseconds += (sinceLastMove - this.#moveMilliseconds) * SMOOTHING;
    }

    #showAt(time: number): void {
        const { start, end } = this.#moving();
        const fraction = Math.min(1, Math.max(0, (time - this.#startedAt) / this.#moveMilliseconds));
        this.show(interpolate.frames(start, end, fraction));
        if (fraction < 1) this.#cancelNextFrame = this.clock.onNextFrame((next) => this.#showAt(next));
    }

    #moving(): { start: Frame; end: Frame } {
        if (this.#start === undefined || this.#end === undefined) throw new Error("Expected a frame to move to before the transition shows one.");
        return { start: this.#start, end: this.#end };
    }
}
