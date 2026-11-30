import { type Command, command } from "@engine/control/command";

/**
 * Starts the playback.
 */
export interface PlayCommand {
    type: "play";
}

/**
 * Pauses the playback.
 */
export interface PauseCommand {
    type: "pause";
}

/**
 * Pauses the playback and shows the frame at index `step`, counted from 0.
 */
export interface SeekCommand {
    type: "seek";
    step: number;
}

/**
 * Sets the playback speed to `factor` times real time.
 */
export interface SpeedCommand {
    type: "speed";
    factor: number;
}

/**
 * A message that a page sends to a player in one of its frames.
 */
export type PlayerCommand = PlayCommand | PauseCommand | SeekCommand | SpeedCommand;

/**
 * Sent once by a controlled player, before its first state.
 */
export interface ReadyEvent {
    type: "ready";
}

/**
 * Sent by a controlled player after every change of its playback. `step` and `last` are frame
 * indices, counted from 0, and `seconds` and `endSeconds` are the times of those frames.
 */
export interface StateEvent {
    type: "state";
    step: number;
    last: number;
    playing: boolean;
    seconds: number;
    endSeconds: number;
    speed: number;
}

/**
 * A message that a controlled player sends.
 */
export type PlayerEvent = ReadyEvent | StateEvent;

const parsers: { [Type in PlayerCommand["type"]]: (message: object) => Command } = {
    play: () => command.play(),
    pause: () => command.pause(),
    seek: (message) => command.seek({ step: numberIn(message, { field: "step" }) }),
    speed: (message) => command.speed({ factor: numberIn(message, { field: "factor" }) }),
};

/**
 * Returns the command in `message`. Fails when `message` is not a command.
 */
export function commandFrom(message: unknown): Command {
    if (typeof message !== "object" || message === null || !("type" in message) || !isCommandType(message.type)) {
        throw new Error(`Expected a player command, such as { type: "play" }, but got ${JSON.stringify(message)}.`);
    }
    return parsers[message.type](message);
}

function isCommandType(type: unknown): type is PlayerCommand["type"] {
    return typeof type === "string" && Object.hasOwn(parsers, type);
}

function numberIn(message: object, { field }: { field: string }): number {
    const value: unknown = Reflect.get(message, field);
    if (typeof value !== "number") {
        throw new Error(`Expected the player command ${JSON.stringify(message)} to have a number in "${field}", but it has ${JSON.stringify(value)}.`);
    }
    return value;
}
