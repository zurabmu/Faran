import type { PlayerEvent } from "@engine/control/protocol";

/**
 * Carries the messages between a player and the page that controls it.
 */
export interface ControlChannel {
    /**
     * Sends `event` to the controlling page.
     */
    send(event: PlayerEvent): void;

    /**
     * Calls `receive` with every message from the controlling page. Returns a function that stops
     * calling it.
     */
    onMessage(receive: (message: unknown) => void): () => void;
}

/**
 * The channel to the page that shows this page in a frame.
 */
export function parentWindow(): ControlChannel {
    return {
        send(event) {
            window.parent.postMessage(event, "*");
        },
        onMessage(receive) {
            const receiveFromParent = (event: MessageEvent) => {
                if (event.source === window.parent) receive(event.data);
            };
            window.addEventListener("message", receiveFromParent);
            return () => window.removeEventListener("message", receiveFromParent);
        },
    };
}
