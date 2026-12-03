import { mount, unmount } from "svelte";
import type { Frame, VisualizationData } from "@engine/data";
import { Playback } from "@engine/playback.svelte";
import Player from "@engine/player/Player.svelte";
import { transition } from "@engine/transition";

const OPEN_LEGEND_MINIMUM_WIDTH = 560;

/**
 * A mounted player.
 */
export interface MountedPlayer {
    readonly playback: Playback;

    /**
     * Adds the frame of a later step. If the player showed the last frame, the player shows the
     * added frame. The player drops the oldest frames beyond the frame limit.
     */
    add(frame: Frame): void;

    destroy(): void;
}

/**
 * How a player shows visualization data.
 */
export interface PlayerOptions {
    readonly autoplay: boolean;
    readonly controls: boolean;
    readonly smoothing: boolean;
    readonly legend: boolean;
    readonly frameLimit?: number;
}

/**
 * Mounts players that show visualization data.
 */
export const player = {
    /**
     * Mounts a player of `data` in `container`. If `controls` is `false`, the caller controls the
     * playback. With `smoothing`, the renderings move smoothly from one frame to the next. The
     * player keeps at most `frameLimit` frames.
     */
    mount(container: HTMLElement, data: VisualizationData, options: PlayerOptions): MountedPlayer {
        const { autoplay, frameLimit = Number.POSITIVE_INFINITY } = options;
        const playback = new Playback({ stepCount: data.frames.length, timeStepSize: data.timeStepSize });
        const shown = new Shown(data);
        const component = mountComponent(container, { shown, playback, options });
        if (autoplay && hasSeveralFrames(data)) playback.play();
        return {
            playback,
            add: (frame) => addFrame(frame, { shown, playback, frameLimit }),
            destroy() {
                playback.pause();
                void unmount(component);
            },
        };
    },
};

class Shown {
    data: VisualizationData;

    constructor(data: VisualizationData) {
        this.data = $state.raw(data);
    }
}

function mountComponent(
    container: HTMLElement,
    { shown, playback, options }: { shown: Shown; playback: Playback; options: PlayerOptions },
): ReturnType<typeof mount> {
    return mount(Player, {
        target: container,
        props: {
            get data() {
                return shown.data;
            },
            get showsControls() {
                return hasSeveralFrames(shown.data) && options.controls;
            },
            playback,
            transition: options.smoothing ? transition.smooth : transition.instant,
            showsLegend: options.legend,
            legendOpen: container.clientWidth >= OPEN_LEGEND_MINIMUM_WIDTH,
        },
    });
}

function addFrame(frame: Frame, { shown, playback, frameLimit }: { shown: Shown; playback: Playback; frameLimit: number }): void {
    const showsLastFrame = playback.step === shown.data.frames.length - 1;
    const { data, dropped } = withFrame(shown.data, { frame, frameLimit });
    shown.data = data;
    const lastStep = data.frames.length - 1;
    playback.resize({ stepCount: data.frames.length, step: showsLastFrame ? lastStep : playback.step - dropped });
}

function withFrame(data: VisualizationData, { frame, frameLimit }: { frame: Frame; frameLimit: number }): { data: VisualizationData; dropped: number } {
    const frames = [...data.frames, frame];
    const dropped = Math.max(0, frames.length - frameLimit);
    return { data: { ...data, frames: frames.slice(dropped) }, dropped };
}

function hasSeveralFrames(data: VisualizationData): boolean {
    return data.frames.length > 1;
}
