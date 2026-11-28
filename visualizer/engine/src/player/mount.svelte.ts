import { mount, unmount } from "svelte";
import type { Animation, Frame } from "@engine/animation";
import { Playback } from "@engine/playback.svelte";
import Player from "@engine/player/Player.svelte";

const OPEN_LEGEND_MINIMUM_WIDTH = 560;

/**
 * A mounted animation player.
 */
export interface MountedAnimation {
    readonly playback: Playback;

    /**
     * Adds the frame of a later step. The player keeps showing the last frame if it showed it
     * before, and drops the oldest frames beyond the frame limit.
     */
    add(frame: Frame): void;

    destroy(): void;
}

/**
 * Mounts an animation player in `container`. If `controls` is `false`, the caller controls the
 * playback. The player keeps at most `frameLimit` frames.
 */
export function mountAnimation(
    container: HTMLElement,
    animation: Animation,
    { autoplay, controls, frameLimit = Number.POSITIVE_INFINITY }: { autoplay: boolean; controls: boolean; frameLimit?: number },
): MountedAnimation {
    const playback = new Playback({ stepCount: animation.frames.length, timeStepSize: animation.timeStepSize });
    const isWide = container.clientWidth >= OPEN_LEGEND_MINIMUM_WIDTH;
    let shown = $state.raw(animation);
    const player = mount(Player, {
        target: container,
        props: {
            get animation() {
                return shown;
            },
            get showsControls() {
                return hasSeveralFrames(shown) && controls;
            },
            playback,
            legendOpen: isWide,
        },
    });
    const startsPlaying = autoplay && hasSeveralFrames(animation);
    if (startsPlaying) playback.play();
    return {
        playback,
        add(frame) {
            const showsLastFrame = playback.step === shown.frames.length - 1;
            const { animation: next, dropped } = withFrame(shown, { frame, frameLimit });
            shown = next;
            const lastStep = next.frames.length - 1;
            playback.resize({ stepCount: next.frames.length, step: showsLastFrame ? lastStep : playback.step - dropped });
        },
        destroy() {
            playback.pause();
            void unmount(player);
        },
    };
}

function withFrame(animation: Animation, { frame, frameLimit }: { frame: Frame; frameLimit: number }): { animation: Animation; dropped: number } {
    const frames = [...animation.frames, frame];
    const dropped = Math.max(0, frames.length - frameLimit);
    return { animation: { ...animation, frames: frames.slice(dropped) }, dropped };
}

function hasSeveralFrames(animation: Animation): boolean {
    return animation.frames.length > 1;
}
