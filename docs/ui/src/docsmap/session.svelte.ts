import { proxy, transfer } from "comlink";
import { prefersReducedMotion } from "svelte/motion";
import { ExportedVisualization, showLiveVisualization } from "@/shared/player";
import { canvasEngineUrl, pythonAssetsUrl } from "@/shared/site";
import { type ConnectedWorker, failureMessage, RestartingWorker } from "@/shared/worker";
import type { MapLayout } from "@/docsmap/layout";
import type { NavigationLayout } from "@/docsmap/messages";
import type { NavigationWorker } from "@/docsmap/worker";

interface MapViewer {
    readonly visualization: ExportedVisualization;
    readonly port: MessagePort;
}

/**
 * Runs the docs map's planner. Aiming at a place before the planner is ready aims at it once it is.
 */
export class MapSession {
    status = $state("");
    ready = $state(false);
    failed = $state(false);
    aimedAt = $state(-1);
    stepMilliseconds = $state(0);

    readonly #worker = new RestartingWorker<NavigationWorker>({ create: createNavigationWorker, onStart: (worker) => void this.#loadPlanner(worker) });
    readonly #showStatusProxy = proxy((text: string) => this.#showStatus(text));
    readonly #showPlanningTimeProxy = proxy((milliseconds: number) => (this.stepMilliseconds = milliseconds));
    #viewer: MapViewer | undefined;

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

    /**
     * Shows the planner's steps in `frame`, once the session is ready. Returns a function that
     * stops waiting for the viewer in `frame` to load.
     */
    showIn(frame: HTMLIFrameElement): () => void {
        return showLiveVisualization(frame, this.#loadedViewer());
    }

    /** Returns a function that stops following. */
    followPage(): () => void {
        return this.#worker.followPage();
    }

    stop(): void {
        this.#worker.stop();
    }

    async #loadPlanner(worker: ConnectedWorker<NavigationWorker>): Promise<void> {
        this.#reset();
        this.status = "Loading Faran in your browser…";
        try {
            const page = await worker.call((exposed) => exposed.load(plannerOptions(this.layout), this.#showStatusProxy));
            await this.#runPlanner(worker, new ExportedVisualization(page));
        } catch (error: unknown) {
            this.#fail(failureMessage(error));
        }
    }

    #runPlanner(worker: ConnectedWorker<NavigationWorker>, visualization: ExportedVisualization): Promise<void> {
        const { port1, port2 } = new MessageChannel();
        this.#viewer = { visualization, port: port2 };
        const running = worker.call((exposed) => exposed.run(transfer(port1, [port1]), this.#showPlanningTimeProxy));
        this.#becomeReady();
        return running;
    }

    #reset(): void {
        this.#viewer = undefined;
        this.ready = false;
        this.failed = false;
        this.stepMilliseconds = 0;
    }

    #showStatus(text: string): void {
        this.status = `${text}…`;
    }

    #becomeReady(): void {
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

    #loadedViewer(): MapViewer {
        if (this.#viewer === undefined) throw new Error("Expected the docs map viewer to be loaded before it is shown, but it is not loaded yet.");
        return this.#viewer;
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

function plannerOptions(layout: MapLayout): { assetsUrl: string; engineUrl: string; layout: NavigationLayout } {
    return { assetsUrl: pythonAssetsUrl(), engineUrl: canvasEngineUrl(), layout: navigationLayout(layout) };
}

function navigationLayout({ width, height, places, obstacles, start }: MapLayout): NavigationLayout {
    const up = ([x, y]: readonly [number, number]) => [x, height - y] as const;
    return {
        width,
        height,
        places: [...places.map(up), up([start.x, start.y])],
        obstacles: obstacles.map(({ center, radius }) => ({ center: up(center), radius })),
        start: { x: start.x, y: height - start.y, heading: -start.heading },
    };
}
