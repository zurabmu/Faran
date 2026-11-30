import type { Playback } from "@engine/playback.svelte";

export interface Command {
    /**
     * Runs the command on `playback`.
     */
    runOn(playback: Playback): void;
}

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
