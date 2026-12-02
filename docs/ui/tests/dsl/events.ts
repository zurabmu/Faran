interface State {
    readonly step: number;
    readonly last: number;
    readonly playing: boolean;
    readonly seconds: number;
    readonly endSeconds: number;
}

/**
 * The messages that an exported visualization sends to the visualization player.
 */
export const events = {
    ready: () => ({ type: "ready" }),
    state: ({ step = 0, last = 9, playing = false, seconds = 0, endSeconds = 0.9 }: Partial<State> = {}) => ({
        type: "state",
        step,
        last,
        playing,
        seconds,
        endSeconds,
    }),
};
