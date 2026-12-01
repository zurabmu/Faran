interface PlayCommand {
    readonly type: "play";
}

interface PauseCommand {
    readonly type: "pause";
}

interface SeekCommand {
    readonly type: "seek";
    readonly step: number;
}

interface SpeedCommand {
    readonly type: "speed";
    readonly factor: number;
}

/**
 * A message that an exported visualization page in a frame runs on its playback.
 */
export type PlayerCommand = PlayCommand | PauseCommand | SeekCommand | SpeedCommand;

interface ReadyEvent {
    readonly type: "ready";
}

/**
 * The playback of an exported visualization page after a change.
 */
export interface StateEvent {
    readonly type: "state";
    readonly step: number;
    readonly last: number;
    readonly playing: boolean;
    readonly seconds: number;
    readonly endSeconds: number;
}

/**
 * A message that an exported visualization page in a frame sends to the page around the frame.
 */
export type PlayerEvent = ReadyEvent | StateEvent;
