import type { Frame, Rendering, VisualizationData } from "@engine/data";
import type { Playback } from "@engine/playback.svelte";
import type { FrameTransition } from "@engine/transition";
import { type Framing, view } from "@engine/view";

/**
 * What the player shows of the visualization data at the playback's step, which is the index of a frame.
 */
export class PlayerView {
    readonly frame: Frame;
    readonly lastFrame: Frame;
    readonly framing: Framing;
    readonly hasSidePanel: boolean;
    sceneFrame: Frame;

    /**
     * The `transition` of `shown` decides how the scene moves to the frame at the playback's
     * step. Only the first `transition` is used.
     */
    constructor(
        shown: () => {
            readonly data: VisualizationData;
            readonly playback: Playback;
            readonly transition: (show: (frame: Frame) => void) => FrameTransition;
        },
    ) {
        this.frame = $derived(frameAt(shown().data, shown().playback.step));
        this.lastFrame = $derived(frameAt(shown().data, shown().data.frames.length - 1));
        this.framing = $derived(view.framingOf({ region: shown().data.region, renderings: everyRenderingOf(shown().data) }));
        this.hasSidePanel = $derived(hasInfoOrCharts(shown().data));
        this.sceneFrame = $state.raw(this.frame);
        const moving = shown().transition((frame) => (this.sceneFrame = frame));
        $effect(() => moving.moveTo(this.frame));
        $effect(() => () => moving.stop());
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
