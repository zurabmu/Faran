import { type FrameClock, screenFrames } from "@engine/frames";
import { StepTimer } from "@engine/timer";

/**
 * Steps through the frames of a visualization, one step every `timeStepSize` seconds of real time
 * at the playback speed. Playing from the last step starts over. Time is measured at the frames of `clock`.
 */
export class Playback {
    readonly timeStepSize: number;
    readonly #clock: FrameClock;
    #stepCount = $state(1);
    #step = $state(0);
    #playing = $state(false);
    #speed = 1;
    #cancelNextFrame = () => {};
    #listeners: (() => void)[] = [];

    /**
     * `clock` defaults to the frames the browser paints.
     */
    constructor({ stepCount, timeStepSize, clock = screenFrames }: { stepCount: number; timeStepSize: number; clock?: FrameClock }) {
        checkStepCount(stepCount);
        this.#stepCount = stepCount;
        this.timeStepSize = timeStepSize;
        this.#clock = clock;
    }

    get stepCount(): number {
        return this.#stepCount;
    }

    /**
     * Changes the number of steps to `stepCount` and moves to `step`, clamped to the new steps,
     * without pausing. Fails when `stepCount` is less than one.
     */
    resize({ stepCount, step }: { stepCount: number; step: number }): void {
        checkStepCount(stepCount);
        this.#stepCount = stepCount;
        this.#step = this.#clampToSteps(Math.round(step));
        this.#notify();
    }

    get step(): number {
        return this.#step;
    }

    get playing(): boolean {
        return this.#playing;
    }

    /**
     * The playback speed, as a multiple of real time.
     */
    get speed(): number {
        return this.#speed;
    }

    set speed(speed: number) {
        if (!(speed > 0)) throw new Error(`Expected a positive playback speed, but got ${speed}.`);
        this.#speed = speed;
        this.#notify();
    }

    /**
     * Calls `listener` after every change of the step, of playing or of the speed. Returns a
     * function that stops calling it.
     */
    onChange(listener: () => void): () => void {
        this.#listeners.push(listener);
        return () => {
            this.#listeners = this.#listeners.filter((candidate) => candidate !== listener);
        };
    }

    play(): void {
        if (this.#playing) return;
        if (this.#atLastStep) this.#step = 0;
        this.#playing = true;
        this.#requestFrame(new StepTimer({ timeStepSize: this.timeStepSize, startTime: this.#clock.now() }));
        this.#notify();
    }

    pause(): void {
        this.#stop();
        this.#notify();
    }

    toggle(): void {
        if (this.#playing) this.pause();
        else this.play();
    }

    /**
     * Pauses and moves to `step`, clamped to the steps of the visualization.
     */
    seek(step: number): void {
        this.#stop();
        this.#step = this.#clampToSteps(Math.round(step));
        this.#notify();
    }

    get #lastStep(): number {
        return this.stepCount - 1;
    }

    get #atLastStep(): boolean {
        return this.#step >= this.#lastStep;
    }

    #clampToSteps(step: number): number {
        return Math.min(this.#lastStep, Math.max(0, step));
    }

    #requestFrame(timer: StepTimer): void {
        this.#cancelNextFrame = this.#clock.onNextFrame((time) => this.#showFrameAt(time, timer));
    }

    #showFrameAt(time: number, timer: StepTimer): void {
        const steps = timer.stepsDueAt(time, { speed: this.#speed });
        if (steps > 0) this.#advanceBy(steps);
        if (this.#playing) this.#requestFrame(timer);
    }

    #advanceBy(steps: number): void {
        this.#step = this.#clampToSteps(this.#step + steps);
        if (this.#atLastStep) this.#playing = false;
        this.#notify();
    }

    #stop(): void {
        this.#cancelNextFrame();
        this.#playing = false;
    }

    #notify(): void {
        for (const listener of this.#listeners) listener();
    }
}

function checkStepCount(stepCount: number): void {
    if (stepCount < 1) throw new Error(`Expected a visualization with at least one step, but it has ${stepCount}.`);
}
