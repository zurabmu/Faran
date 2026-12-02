import type { ExportedVisualization } from "@/shared/player/exported";
import type { PlayerCommand } from "@/shared/player/protocol";

/**
 * A frame that shows an exported visualization and carries the messages between the
 * visualization and the visualization player.
 */
export interface VisualizationFrame {
    /**
     * Loads `visualization` into the frame.
     */
    load(visualization: ExportedVisualization): void;

    /**
     * Sends `command` to the visualization in the frame.
     */
    send(command: PlayerCommand): void;

    /**
     * Calls `receive` with every message from the visualization in the frame. Returns a function
     * that stops calling `receive`.
     */
    onMessage(receive: (message: unknown) => void): () => void;
}

/**
 * The visualization frame that `element` shows on the page.
 */
export function visualizationFrame(element: HTMLIFrameElement): VisualizationFrame {
    const frameWindow = windowOf(element);
    return {
        load(visualization) {
            visualization.loadInto(element);
        },
        send(command) {
            frameWindow.postMessage(command, "*");
        },
        onMessage(receive) {
            const receiveFromFrame = ({ source, data }: MessageEvent) => {
                if (source === frameWindow) receive(data);
            };
            window.addEventListener("message", receiveFromFrame);
            return () => window.removeEventListener("message", receiveFromFrame);
        },
    };
}

function windowOf(element: HTMLIFrameElement): Window {
    if (element.contentWindow === null) throw new Error("Expected the frame of the visualization to be in a document, but the frame has no window.");
    return element.contentWindow;
}
