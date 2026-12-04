import type { ExportedVisualization } from "@/shared/player/exported";
import { listen } from "@/shared/dom/events";

const CONNECT_MESSAGE = { type: "connect" } as const;

/**
 * Loads the live viewer `visualization` into `frame` and connects the viewer to `port` once the
 * viewer has loaded. The viewer shows the encoded parts that arrive at `port`. Returns a function
 * that stops waiting for the viewer to load.
 */
export function showLiveVisualization(frame: HTMLIFrameElement, { visualization, port }: { visualization: ExportedVisualization; port: MessagePort }): () => void {
    const stopWaiting = listen(frame, "load", () => connect(frame, port), { once: true });
    visualization.loadInto(frame);
    return stopWaiting;
}

function connect(frame: HTMLIFrameElement, port: MessagePort): void {
    if (frame.contentWindow === null) throw new Error("Expected the frame of the live viewer to be in a document, but the frame has no window.");
    frame.contentWindow.postMessage(CONNECT_MESSAGE, "*", [port]);
}
