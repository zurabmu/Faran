import { mount, unmount } from "svelte";
import type { Frame, VisualizationData } from "@engine/data";
import { Playback } from "@engine/playback.svelte";
import Player from "@engine/player/Player.svelte";
import { transition } from "@engine/transition";

const OPEN_LEGEND_MINIMUM_WIDTH = 560;

type MountedComponent = ReturnType<typeof mount>;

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
    /**
     * Whether the player starts playing once it is mounted, when the data has several frames.
     */
    readonly autoplay: boolean;

    /**
     * Whether the player shows controls when the data has several frames. Without controls, the
     * caller controls the playback.
     */
    readonly controls: boolean;

    /**
     * Whether the renderings move smoothly from one frame to the next, instead of jumping.
     */
    readonly smoothing: boolean;

    /**
     * Whether the player shows a legend.
     */
    readonly legend: boolean;

    /**
     * The largest number of frames that the player keeps. Older frames are dropped.
     */
    readonly frameLimit: number;
}

/**
 * Mounts players that show visualization data.
 */
export const player = {
    /**
     * Mounts a player of `data` in `container`.
     */
    mount(container: HTMLElement, data: VisualizationData, { autoplay, controls, smoothing, legend, frameLimit }: PlayerOptions): MountedPlayer {
        const playback = new Playback({ stepCount: data.frames.length, timeStepSize: data.timeStepSize });
        const shown = new Shown(data);
        const component = mountComponent(container, { shown, playback, controls, smoothing, legend });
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
    { shown, playback, controls, smoothing, legend }: { shown: Shown; playback: Playback; controls: boolean; smoothing: boolean; legend: boolean },
): MountedComponent {
    return mount(Player, {
        target: container,
        props: {
            get data() {
                return shown.data;
            },
            get showsControls() {
                return hasSeveralFrames(shown.data) && controls;
            },
            playback,
            transition: smoothing ? transition.smooth : transition.instant,
            showsLegend: legend,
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
