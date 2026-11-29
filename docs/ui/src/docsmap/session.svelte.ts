import type { Frame, Rendering, VisualizationData } from "@engine";
import { proxy } from "comlink";
import { prefersReducedMotion } from "svelte/motion";
import { pythonAssetsUrl } from "@/shared/site";
import { type ConnectedWorker, failureMessage, RestartingWorker } from "@/shared/worker";
import type { MapLayout } from "@/docsmap/layout";
import type { NavigationLayout } from "@/docsmap/messages";
import { FramePlayback } from "@/docsmap/playback";
import type { NavigationWorker } from "@/docsmap/worker";

const EMPTY_FRAME: Frame = { step: 0, renderings: [], info: [], samples: [] };
const PLANNING_TIME = "Planning time";

/**
 * Runs the docs map's planner. Aiming at a place before the planner is ready aims at it once it is.
 */
export class MapSession {
    background: readonly Rendering[] = $state.raw([]);
    frame: Frame = $state.raw(EMPTY_FRAME);
    status = $state("");
    ready = $state(false);
    failed = $state(false);
    aimedAt = $state(-1);
    stepMilliseconds = $state(0);

    readonly #worker = new RestartingWorker<NavigationWorker>({ create: createNavigationWorker, onStart: (worker) => void this.#loadPlanner(worker) });
    readonly #playback = new FramePlayback((frame) => (this.frame = frame));
    readonly #showStatusProxy = proxy((text: string) => this.#showStatus(text));
    readonly #showStepProxy = proxy((data: VisualizationData) => this.#showStep(data));

    constructor(private readonly layout: MapLayout) {}

    /**
     * Loads the planner, unless that has already started.
     */
    start(): void {
        this.#worker.start();
    }

    /**
     * Plans towards the place with the given index, where the last index is the start.
     */
    aim(index: number): void {
        if (index === this.aimedAt) return;
        this.aimedAt = index;
        this.start();
        if (this.ready) this.#sendAim();
    }

    /** Returns a function that stops following. */
    followPage(): () => void {
        return this.#worker.followPage();
    }

    stop(): void {
        this.#worker.stop();
        this.#playback.stop();
    }

    async #loadPlanner(worker: ConnectedWorker<NavigationWorker>): Promise<void> {
        this.#reset();
        this.status = "Loading Faran in your browser…";
        try {
            await worker.call((exposed) => exposed.start(plannerOptions(this.layout), this.#showStatusProxy, this.#showStepProxy));
        } catch (error: unknown) {
            this.#fail(failureMessage(error));
        }
    }

    #reset(): void {
        this.#playback.stop();
        this.background = [];
        this.frame = EMPTY_FRAME;
        this.ready = false;
        this.failed = false;
        this.stepMilliseconds = 0;
    }

    #showStatus(text: string): void {
        this.status = `${text}…`;
    }

    #showStep({ background, frames }: VisualizationData): void {
        if (!this.ready) this.#becomeReady(background);
        for (const frame of frames) this.#playFrame(frame);
    }

    #playFrame(frame: Frame): void {
        this.#playback.play(frame);
        const milliseconds = planningMilliseconds(frame);
        const hasPlanned = milliseconds > 0;
        if (hasPlanned) this.stepMilliseconds = milliseconds;
    }

    #becomeReady(background: readonly Rendering[]): void {
        this.background = background;
        this.ready = true;
        this.status = "";
        const hasAimed = this.aimedAt >= 0;
        if (hasAimed) this.#sendAim();
    }

    #sendAim(): void {
        const aim = { place: this.aimedAt, instantly: prefersReducedMotion.current };
        this.#connected()
            .call((exposed) => exposed.aim(aim))
            .catch((error: unknown) => this.#fail(failureMessage(error)));
    }

    #fail(message: string): void {
        this.failed = true;
        this.status = "The planner could not start in this browser.";
        console.error(`The docs map planner failed: ${message}`);
        this.#worker.restartOnReturn();
    }

    #connected(): ConnectedWorker<NavigationWorker> {
        const worker = this.#worker.current;
        if (worker === undefined) throw new Error("The docs map planner was aimed before its worker started.");
        return worker;
    }
}

function createNavigationWorker(): Worker {
    return new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
}

function planningMilliseconds({ step, info }: Frame): number {
    const row = info.find(({ label }) => label === PLANNING_TIME);
    if (row === undefined) throw new Error(`Expected step ${step} of the docs map to have the info row "${PLANNING_TIME}", but it has ${JSON.stringify(info.map(({ label }) => label))}.`);
    return row.value;
}

function plannerOptions(layout: MapLayout): { assetsUrl: string; layout: NavigationLayout } {
    return { assetsUrl: pythonAssetsUrl(), layout: navigationLayout(layout) };
}

function navigationLayout({ height, places, obstacles, start }: MapLayout): NavigationLayout {
    const up = ([x, y]: readonly [number, number]) => [x, height - y] as const;
    return {
        places: [...places.map(up), up([start.x, start.y])],
        obstacles: obstacles.map(({ center, radius }) => ({ center: up(center), radius })),
        start: { x: start.x, y: height - start.y, heading: -start.heading },
    };
}
