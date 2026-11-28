import type { Animation, Frame, Rendering } from "@engine/animation";
import type { Playback } from "@engine/playback.svelte";
import { type Bounds, boundsOf } from "@engine/view";

/**
 * What the player shows of an animation at the playback's step, which is the index of a frame.
 */
export class PlayerView {
    readonly frame: Frame;
    readonly lastFrame: Frame;
    readonly bounds: Bounds;
    readonly hasSidePanel: boolean;

    constructor(shown: () => { readonly animation: Animation; readonly playback: Playback }) {
        this.frame = $derived(frameAt(shown().animation, shown().playback.step));
        this.lastFrame = $derived(frameAt(shown().animation, shown().animation.frames.length - 1));
        this.bounds = $derived(boundsOf(everyRenderingOf(shown().animation)));
        this.hasSidePanel = $derived(hasInfoOrCharts(shown().animation));
    }
}

function frameAt(animation: Animation, index: number): Frame {
    const frame = animation.frames[index];
    if (frame === undefined) throw new Error(`Expected the animation to have a frame at index ${index}, but it has ${animation.frames.length} frames.`);
    return frame;
}

function hasInfoOrCharts(animation: Animation): boolean {
    return animation.charts.length > 0 || animation.frames.some((frame) => frame.info.length > 0);
}

function everyRenderingOf(animation: Animation): Rendering[] {
    return [...animation.background, ...animation.frames.flatMap((frame) => frame.renderings)];
}
