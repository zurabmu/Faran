import type { PlayerControls } from "@/shared/player/controls";
import type { PlayerCommand, PlayerEvent, StateEvent } from "@/shared/player/protocol";

/**
 * Player controls for an exported visualization page in a frame. The player is not ready until
 * the page in the frame that `connect` receives sends the state of the playback.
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

    #page: Window | undefined = undefined;

    /**
     * Mirrors and drives the visualization page in `frame`. Every page that the frame loads plays at
     * the speed picked so far. Returns a function that disconnects the player from the frame.
     */
    connect(frame: HTMLIFrameElement): () => void {
        const page = windowOf(frame);
        this.#page = page;
        const sendSpeed = () => this.#send({ type: "speed", factor: this.speed });
        const mirrorState = ({ source, data }: MessageEvent<PlayerEvent>) => {
            if (source === page && data.type === "state") this.#mirror(data);
        };
        frame.addEventListener("load", sendSpeed);
        window.addEventListener("message", mirrorState);
        return () => {
            frame.removeEventListener("load", sendSpeed);
            window.removeEventListener("message", mirrorState);
            this.#page = undefined;
            this.ready = false;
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

    #mirror(state: StateEvent): void {
        this.ready = true;
        this.playing = state.playing;
        this.step = state.step;
        this.last = state.last;
        this.seconds = state.seconds;
        this.endSeconds = state.endSeconds;
    }

    #send(command: PlayerCommand): void {
        if (this.#page === undefined) throw new Error("The visualization player is not connected to a frame.");
        this.#page.postMessage(command, "*");
    }
}

function windowOf(frame: HTMLIFrameElement): Window {
    if (frame.contentWindow === null) throw new Error("The frame of the visualization page is not in a document.");
    return frame.contentWindow;
}
