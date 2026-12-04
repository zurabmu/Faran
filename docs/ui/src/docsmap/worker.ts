import { expose } from "comlink";
import { labExport } from "@/shared/python";
import type { NavigationLayout } from "@/docsmap/messages";

interface Navigation {
    readonly run: {
        callKwargs(options: { send: (part: string) => void; planned: (milliseconds: number) => void }): Promise<void>;
    };
    aim(place: number): void;
    arrive_instantly(place: number): void;
}

/**
 * The Python class `DocsMap` of the `lab` package.
 */
interface DocsMap {
    from_layout(layout: string): Navigation;
    readonly viewer: {
        callKwargs(options: { engine_url: string }): string;
    };
}

interface PlannerOptions {
    readonly assetsUrl: string;
    readonly engineUrl: string;
    readonly layout: NavigationLayout;
}

const loadDocsMap = labExport<DocsMap>("DocsMap");
let navigation: Navigation | undefined;

const navigationWorker = {
    /**
     * Loads the planner for `layout`, and returns the viewer of the docs map as an exported
     * visualization that loads the canvas engine from `engineUrl`. `report` receives status texts.
     */
    async load({ assetsUrl, engineUrl, layout }: PlannerOptions, report: (text: string) => void): Promise<string> {
        const docsMap = await loadDocsMap({ assetsUrl, report });
        navigation = docsMap.from_layout(JSON.stringify(layout));
        return docsMap.viewer.callKwargs({ engine_url: engineUrl });
    },

    /**
     * Runs the loaded planner until the worker ends, and sends the encoded visualization to
     * `port`. `planned` receives how long each planner step took, in milliseconds.
     */
    run(port: MessagePort, planned: (milliseconds: number) => void): Promise<void> {
        return loaded().run.callKwargs({ send: (part) => port.postMessage(part), planned });
    },

    /**
     * Moves towards the place one step at a time, or arrives there at once when `instantly` is set.
     */
    aim({ place, instantly }: { place: number; instantly: boolean }): void {
        if (instantly) loaded().arrive_instantly(place);
        else loaded().aim(place);
    },
};

/**
 * The docs map planner that `docsmap/worker.ts` exposes.
 */
export type NavigationWorker = typeof navigationWorker;

expose(navigationWorker);

function loaded(): Navigation {
    if (navigation === undefined) throw new Error("Expected the docs map planner to be loaded before it is used, but it is not loaded yet.");
    return navigation;
}
