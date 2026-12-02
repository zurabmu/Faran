/**
 * A visualization that the visualizer exported for a `VisualizationPlayer` to play.
 */
export class ExportedVisualization {
    readonly #page: string;

    constructor(exported: string) {
        this.#page = exported;
    }

    /**
     * Loads the visualization into `frame`.
     */
    loadInto(frame: HTMLIFrameElement): void {
        frame.srcdoc = this.#page;
    }
}
