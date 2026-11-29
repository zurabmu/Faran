import type { VisualizationData, Frame, Rendering } from "@engine/data";
import type { Playback } from "@engine/playback.svelte";
import { type Bounds, view } from "@engine/view";

/**
 * What the player shows of the visualization data at the playback's step, which is the index of a frame.
 */
export class PlayerView {
    readonly frame: Frame;
    readonly lastFrame: Frame;
    readonly bounds: Bounds;
    readonly hasSidePanel: boolean;

    constructor(shown: () => { readonly data: VisualizationData; readonly playback: Playback }) {
        this.frame = $derived(frameAt(shown().data, shown().playback.step));
        this.lastFrame = $derived(frameAt(shown().data, shown().data.frames.length - 1));
        this.bounds = $derived(view.boundsOf(everyRenderingOf(shown().data)));
        this.hasSidePanel = $derived(hasInfoOrCharts(shown().data));
    }
}

function frameAt(data: VisualizationData, index: number): Frame {
    const frame = data.frames[index];
    if (frame === undefined) throw new Error(`Expected the visualization data to have a frame at index ${index}, but it has ${data.frames.length} frames.`);
    return frame;
}

function hasInfoOrCharts(data: VisualizationData): boolean {
    return data.charts.length > 0 || data.frames.some((frame) => frame.info.length > 0);
}

function everyRenderingOf(data: VisualizationData): Rendering[] {
    return [...data.background, ...data.frames.flatMap((frame) => frame.renderings)];
}
