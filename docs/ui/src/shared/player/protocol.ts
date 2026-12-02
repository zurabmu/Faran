/**
 * Starts the playback.
 */
interface PlayCommand {
    readonly type: "play";
}

/**
 * Pauses the playback.
 */
interface PauseCommand {
    readonly type: "pause";
}

/**
 * Pauses the playback and shows the frame at index `step`, counted from 0.
 */
interface SeekCommand {
    readonly type: "seek";
    readonly step: number;
}

/**
 * Sets the playback speed to `factor` times real time.
 */
interface SpeedCommand {
    readonly type: "speed";
    readonly factor: number;
}

/**
 * A message that the visualization player sends to an exported visualization.
 */
export type PlayerCommand = PlayCommand | PauseCommand | SeekCommand | SpeedCommand;

/**
 * The playback of an exported visualization. `step` and `last` are frame indices, counted from 0.
 * `seconds` and `endSeconds` are the times of the frames at those indices.
 */
export interface PlaybackState {
    readonly step: number;
    readonly last: number;
    readonly playing: boolean;
    readonly seconds: number;
    readonly endSeconds: number;
}

/**
 * The functions that handle the events from an exported visualization.
 */
export interface PlayerEventHandlers {
    /**
     * Called once, before the first state.
     */
    readonly ready: () => void;

    /**
     * Called after every change of the playback.
     */
    readonly state: (state: PlaybackState) => void;
}

interface FieldKinds {
    number: number;
    boolean: boolean;
}

const eventTypes: { [Type in keyof PlayerEventHandlers]: (message: object, handlers: PlayerEventHandlers) => void } = {
    ready: (_, handlers) => handlers.ready(),
    state: (message, handlers) => handlers.state(stateIn(message)),
};

/**
 * Passes `message` to the handler for the type of the message. Fails on a message that is not a
 * player event.
 */
export function handleEvent(message: unknown, handlers: PlayerEventHandlers): void {
    if (typeof message !== "object" || message === null || !("type" in message) || !isEventType(message.type)) {
        throw new Error(`Expected a player event, such as { type: "ready" }, but got ${JSON.stringify(message)}.`);
    }
    eventTypes[message.type](message, handlers);
}

function isEventType(type: unknown): type is keyof PlayerEventHandlers {
    return typeof type === "string" && Object.hasOwn(eventTypes, type);
}

function stateIn(message: object): PlaybackState {
    return {
        step: fieldIn(message, { field: "step", kind: "number" }),
        last: fieldIn(message, { field: "last", kind: "number" }),
        playing: fieldIn(message, { field: "playing", kind: "boolean" }),
        seconds: fieldIn(message, { field: "seconds", kind: "number" }),
        endSeconds: fieldIn(message, { field: "endSeconds", kind: "number" }),
    };
}

function fieldIn<Kind extends keyof FieldKinds>(message: object, { field, kind }: { field: string; kind: Kind }): FieldKinds[Kind] {
    const value: unknown = Reflect.get(message, field);
    if (typeof value !== kind) {
        throw new Error(`Expected the player event ${JSON.stringify(message)} to have a ${kind} in "${field}", but "${field}" holds ${JSON.stringify(value)}.`);
    }
    // The typeof check above guarantees the kind, but TypeScript cannot narrow by a generic kind.
    return value as FieldKinds[Kind];
}
