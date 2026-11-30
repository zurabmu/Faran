import { type ControlChannel, parentWindow } from "@engine/control/channel";
import { commandFrom, type StateEvent } from "@engine/control/protocol";
import type { Playback } from "@engine/playback.svelte";

export type { ControlChannel } from "@engine/control/channel";
export type {
    PauseCommand,
    PlayCommand,
    PlayerCommand,
    PlayerEvent,
    ReadyEvent,
    SeekCommand,
    SpeedCommand,
    StateEvent,
} from "@engine/control/protocol";

/**
 * Lets another page control a player.
 */
export const control = {
    /**
     * Runs the commands that come through `channel` on `playback`, and sends the state of
     * `playback` after every change. Fails on a message that is not a command. Returns a function
     * that disconnects the channel.
     */
    connect(playback: Playback, channel: ControlChannel): () => void {
        channel.send({ type: "ready" });
        const sendState = () => channel.send(stateOf(playback));
        sendState();
        const stopSending = playback.onChange(sendState);
        const stopReceiving = channel.onMessage((message) => commandFrom(message).runOn(playback));
        return () => {
            stopSending();
            stopReceiving();
        };
    },

    parentWindow,
};

function stateOf(playback: Playback): StateEvent {
    const last = playback.stepCount - 1;
    return {
        type: "state",
        step: playback.step,
        last,
        playing: playback.playing,
        seconds: playback.step * playback.timeStepSize,
        endSeconds: last * playback.timeStepSize,
        speed: playback.speed,
    };
}
