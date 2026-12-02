import type { ExportedVisualization, PlayerCommand, VisualizationFrame } from "@/shared/player";

export class StubFrame implements VisualizationFrame {
    readonly loaded: ExportedVisualization[] = [];
    readonly sent: PlayerCommand[] = [];
    #receive: ((message: unknown) => void) | undefined = undefined;

    load(visualization: ExportedVisualization): void {
        this.loaded.push(visualization);
    }

    send(command: PlayerCommand): void {
        this.sent.push(command);
    }

    onMessage(receive: (message: unknown) => void): () => void {
        this.#receive = receive;
        return () => {
            this.#receive = undefined;
        };
    }

    deliver(message: unknown): void {
        if (this.#receive === undefined) throw new Error("Expected the player to listen to the messages of the frame before a message is delivered.");
        this.#receive(message);
    }
}
