import type { PauseCommand, PlayCommand, ReadyEvent, SeekCommand, SpeedCommand, StateEvent } from "@engine";

/**
 * The commands that a page sends to a controlled player.
 */
export const commands = {
    play: (): PlayCommand => ({ type: "play" }),
    pause: (): PauseCommand => ({ type: "pause" }),
    seek: ({ step }: { step: number }): SeekCommand => ({ type: "seek", step }),
    speed: ({ factor }: { factor: number }): SpeedCommand => ({ type: "speed", factor }),
};

/**
 * The events that a controlled player sends.
 */
export const events = {
    ready: (): ReadyEvent => ({ type: "ready" }),
    state: (state: Omit<StateEvent, "type">): StateEvent => ({ type: "state", ...state }),
};
