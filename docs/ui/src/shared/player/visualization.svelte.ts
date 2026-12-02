import type { PlayerCommand, PlayerEvent, StateEvent } from "@engine";
import type { PlayerControls } from "@/shared/player/controls";
import type { ExportedVisualization } from "@/shared/player/exported";

/**
 * Player controls for an exported visualization in a frame. The player is not ready until the
 * visualization in the frame sends the state of the playback.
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

    #frameWindow: Window | undefined = undefined;

    /**
     * Shows `visualization` in `frame` at the speed picked so far, and connects the player to the
     * playback of the visualization. Returns a function that disconnects the player from the frame.
     */
    show(visualization: ExportedVisualization, { frame }: { frame: HTMLIFrameElement }): () => void {
        this.#frameWindow = windowOf(frame);
        const stopReceiving = this.#receiveFrom(this.#frameWindow);
        visualization.loadInto(frame);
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

    #receiveFrom(frameWindow: Window): () => void {
        const receive = ({ source, data }: MessageEvent<PlayerEvent>) => {
            if (source === frameWindow) this.#handle(data);
        };
        window.addEventListener("message", receive);
        return () => window.removeEventListener("message", receive);
    }

    #handle(event: PlayerEvent): void {
        if (event.type === "ready") this.changeSpeed(this.speed);
        else this.#mirror(event);
    }

    #mirror(state: StateEvent): void {
        this.ready = true;
        this.playing = state.playing;
        this.step = state.step;
        this.last = state.last;
        this.seconds = state.seconds;
        this.endSeconds = state.endSeconds;
    }

    #send(command: PlayerCommand): void {
        if (this.#frameWindow === undefined) throw new Error("The visualization player is not connected to a frame.");
        this.#frameWindow.postMessage(command, "*");
    }

    #disconnect(): void {
        this.#frameWindow = undefined;
        this.ready = false;
    }
}

function windowOf(frame: HTMLIFrameElement): Window {
    if (frame.contentWindow === null) throw new Error("The frame of the visualization is not in a document.");
    return frame.contentWindow;
}
