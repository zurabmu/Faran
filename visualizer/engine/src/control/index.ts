import { type ControlChannel, parentWindow } from "@engine/control/channel";
import { commandFrom, type PlaybackState, type PlayerCommand } from "@engine/control/protocol";
import type { Playback } from "@engine/playback.svelte";

export type { ControlChannel } from "@engine/control/channel";
export type { PlaybackState, PlayerCommand, PlayerEvent } from "@engine/control/protocol";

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
        const sendState = () => channel.send({ type: "state", ...stateOf(playback) });
        sendState();
        const stopSending = playback.onChange(sendState);
        const stopReceiving = channel.onMessage((message) => run(commandFrom(message), playback));
        return () => {
            stopSending();
            stopReceiving();
        };
    },

    parentWindow,
};

function run(command: PlayerCommand, playback: Playback): void {
    switch (command.type) {
        case "play":
            return playback.play();
        case "pause":
            return playback.pause();
        case "seek":
            return playback.seek(command.step);
        case "speed":
            playback.speed = command.factor;
            return;
    }
}

function stateOf(playback: Playback): PlaybackState {
    const last = playback.stepCount - 1;
    return {
        step: playback.step,
        last,
        playing: playback.playing,
        seconds: playback.step * playback.timeStepSize,
        endSeconds: last * playback.timeStepSize,
        speed: playback.speed,
    };
}
