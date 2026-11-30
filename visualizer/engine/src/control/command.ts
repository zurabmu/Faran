import type { Playback } from "@engine/playback.svelte";

/**
 * A command that the controlling page sent, ready to run on a playback.
 */
export interface Command {
    runOn(playback: Playback): void;
}

/**
 * Creates the commands that the controlling page can send.
 */
export const command = {
    play: (): Command => ({ runOn: (playback) => playback.play() }),
    pause: (): Command => ({ runOn: (playback) => playback.pause() }),
    seek: ({ step }: { step: number }): Command => ({ runOn: (playback) => playback.seek(step) }),
    speed: ({ factor }: { factor: number }): Command => ({
        runOn(playback) {
            playback.speed = factor;
        },
    }),
};
