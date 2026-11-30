/**
 * A message that a page sends to a player in one of its frames. `step` is the index of a frame,
 * starting at 0, and `factor` is the playback speed as a multiple of real time.
 */
export type PlayerCommand = { type: "play" } | { type: "pause" } | { type: "seek"; step: number } | { type: "speed"; factor: number };

/**
 * A message that a controlled player sends. `ready` is sent once, before the first `state`.
 */
export type PlayerEvent = { type: "ready" } | ({ type: "state" } & PlaybackState);

/**
 * The state of a playback. `step` and `last` are frame indices, starting at 0, and `seconds` and
 * `endSeconds` are the times of those frames.
 */
export interface PlaybackState {
    step: number;
    last: number;
    playing: boolean;
    seconds: number;
    endSeconds: number;
    speed: number;
}

/**
 * Returns the command in `message`. Fails when `message` is not a command.
 */
export function commandFrom(message: unknown): PlayerCommand {
    if (isCommand(message)) return message;
    throw new Error(`Expected a player command, such as { type: "play" }, but got ${JSON.stringify(message)}.`);
}

function isCommand(message: unknown): message is PlayerCommand {
    if (typeof message !== "object" || message === null || !("type" in message)) return false;
    if (message.type === "play" || message.type === "pause") return true;
    if (message.type === "seek") return "step" in message && typeof message.step === "number";
    if (message.type === "speed") return "factor" in message && typeof message.factor === "number";
    return false;
}
