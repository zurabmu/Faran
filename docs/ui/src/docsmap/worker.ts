import type { VisualizationData } from "@engine/data";
import { decode } from "@engine/decode";
import { expose } from "comlink";
import { labExport } from "@/shared/python";
import type { NavigationLayout } from "@/docsmap/messages";

interface Navigation {
    run(sink: (part: string) => void): Promise<void>;
    aim(place: number): void;
    arrive_instantly(place: number): void;
}

interface NavigationFactory {
    from_layout(layout: string): Navigation;
}

const loadNavigationFactory = labExport<NavigationFactory>("DocsMap");
let navigation: Navigation | undefined;

const navigationWorker = {
    /**
     * Loads the planner for `layout` and runs it until the worker ends. `report` receives status
     * texts, and `show` receives the visualization data of each planner step.
     */
    async start(options: { assetsUrl: string; layout: NavigationLayout }, report: (text: string) => void, show: (data: VisualizationData) => void): Promise<void> {
        navigation = await createNavigation(options, report);
        await navigation.run(stepsTo(show));
    },

    /**
     * Moves towards the place one step at a time, or arrives there at once when `instantly` is set.
     */
    aim({ place, instantly }: { place: number; instantly: boolean }): void {
        if (navigation === undefined) throw new Error("The docs map worker got a place to aim at before it was started.");
        if (instantly) navigation.arrive_instantly(place);
        else navigation.aim(place);
    },
};

/**
 * The docs map planner that `docsmap/worker.ts` exposes.
 */
export type NavigationWorker = typeof navigationWorker;

expose(navigationWorker);

async function createNavigation({ assetsUrl, layout }: { assetsUrl: string; layout: NavigationLayout }, report: (text: string) => void): Promise<Navigation> {
    const factory = await loadNavigationFactory({ assetsUrl, report });
    return factory.from_layout(JSON.stringify(layout));
}

function stepsTo(show: (data: VisualizationData) => void): (part: string) => void {
    let data: string | undefined;
    return (part) => {
        if (data === undefined) data = part;
        else show(decode.dataWithFrame({ data, frame: part }));
    };
}
