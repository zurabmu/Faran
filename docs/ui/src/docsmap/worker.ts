import { type Animation, animationFrom } from "@engine/animation";
import { expose } from "comlink";
import { labExport } from "@/shared/python";
import type { NavigationLayout } from "@/docsmap/messages";

interface Navigation {
    run(send: (line: string) => void): Promise<void>;
    aim(place: number): void;
    arrive_instantly(place: number): void;
}

interface NavigationFactory {
    from_layout(layout: string): Navigation;
}

const loadNavigationFactory = labExport<NavigationFactory>("Navigation");
let navigation: Navigation | undefined;

const navigationWorker = {
    /**
     * Loads the planner for `layout` and runs it until the worker ends. `report` receives status
     * texts, and `show` receives each planner step as an animation with that one frame.
     */
    async start(options: { assetsUrl: string; layout: NavigationLayout }, report: (text: string) => void, show: (animation: Animation) => void): Promise<void> {
        navigation = await createNavigation(options, report);
        await navigation.run(animationsTo(show));
    },

    /**
     * Drives towards the place one step at a time, or arrives there at once when `instantly` is set.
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

function animationsTo(show: (animation: Animation) => void): (line: string) => void {
    let fixedPart: string | undefined;
    return (line) => {
        if (fixedPart === undefined) fixedPart = line;
        else show(animationFrom(`${fixedPart}\n${line}`));
    };
}
