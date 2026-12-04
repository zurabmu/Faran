/**
 * Delivers the encoded parts of a visualization as they arrive: the visualization data without
 * frames first, then each frame.
 */
export interface LiveParts {
    /**
     * Calls `receive` with each part.
     */
    onPart(receive: (part: string) => void): void;
}

/**
 * The parts that the server of this page sends as server-sent events, until the server sends an
 * `end` event.
 */
export function served(): LiveParts {
    return {
        onPart(receive) {
            const stream = new EventSource(document.URL);
            stream.addEventListener("message", (event) => receive(event.data));
            stream.addEventListener("end", () => stream.close());
        },
    };
}

/**
 * The parts that arrive at the port that the parent page sends with `{ type: "connect" }`.
 */
export function forwarded(): LiveParts {
    return {
        onPart(receive) {
            const connect = ({ source, data, ports: [port] }: MessageEvent) => {
                const isConnectMessage = source === window.parent && isConnect(data) && port !== undefined;
                if (!isConnectMessage) return;
                window.removeEventListener("message", connect);
                port.onmessage = (event) => receive(event.data);
            };
            window.addEventListener("message", connect);
        },
    };
}

function isConnect(message: unknown): boolean {
    return typeof message === "object" && message !== null && "type" in message && message.type === "connect";
}
