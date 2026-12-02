import type { PlayerControls } from "@/shared/player/controls";
import type { ExportedVisualization } from "@/shared/player/exported";
import type { VisualizationFrame } from "@/shared/player/frame";
import { handleEvent, type PlaybackState, type PlayerCommand } from "@/shared/player/protocol";

/**
 * Player controls for an exported visualization. The player is not ready until the visualization
 * sends the state of the playback.
 */
export class VisualizationPlayer implements PlayerControls {
    readonly first = 0;
    ready = $state(false);
    playing = $state(false);
    step = $state(0);
    last = $state(0);
    seconds = $state(0);
    endSeconds = $state(0);
    speed = $state(1);

    #frame: VisualizationFrame | undefined = undefined;

    /**
     * Shows `visualization` in `frame` and connects the player to the playback of the
     * visualization. The player sets the speed picked so far once the visualization is ready.
     * Fails on a message from the frame that is not a player event. Returns a function that
     * disconnects the player from the frame.
     */
    show(visualization: ExportedVisualization, { frame }: { frame: VisualizationFrame }): () => void {
        this.#frame = frame;
        const stopReceiving = frame.onMessage((message) =>
            handleEvent(message, { ready: () => this.changeSpeed(this.speed), state: (state) => this.#copy(state) }),
        );
        frame.load(visualization);
        return () => {
            stopReceiving();
            this.#disconnect();
        };
    }

    toggle(): void {
        this.#send({ type: this.playing ? "pause" : "play" });
    }

    seek(step: number): void {
        this.#send({ type: "seek", step });
    }

    stepBy(count: number): void {
        this.seek(this.step + count);
    }

    changeSpeed(speed: number): void {
        this.speed = speed;
        this.#send({ type: "speed", factor: speed });
    }

    #copy(state: PlaybackState): void {
        this.ready = true;
        this.playing = state.playing;
        this.step = state.step;
        this.last = state.last;
        this.seconds = state.seconds;
        this.endSeconds = state.endSeconds;
    }

    #send(command: PlayerCommand): void {
        if (this.#frame === undefined) throw new Error("The visualization player is not connected to a frame.");
        this.#frame.send(command);
    }

    #disconnect(): void {
        this.#frame = undefined;
        this.ready = false;
    }
}
