import type { ControlChannel, PlayerEvent } from "@engine";

/**
 * A control channel that records the events a player sends, and delivers the messages that the
 * test sends.
 */
export class StubChannel implements ControlChannel {
    readonly sent: PlayerEvent[] = [];
    #receive: ((message: unknown) => void) | undefined;

    send(event: PlayerEvent): void {
        this.sent.push(event);
    }

    onMessage(receive: (message: unknown) => void): () => void {
        this.#receive = receive;
        return () => {
            this.#receive = undefined;
        };
    }

    /**
     * Delivers `message` to the player. Fails when no player listens.
     */
    deliver(message: unknown): void {
        if (this.#receive === undefined) throw new Error("Expected a player to listen to the channel, but none does.");
        this.#receive(message);
    }

    /**
     * The last state the player sent. Fails when the player sent no state.
     */
    get lastState(): PlayerEvent & { type: "state" } {
        const states = this.sent.filter((event): event is PlayerEvent & { type: "state" } => event.type === "state");
        const last = states.at(-1);
        if (last === undefined) throw new Error("Expected the player to have sent a state, but it sent none.");
        return last;
    }
}
