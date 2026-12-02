import { proxy } from "comlink";
import { ExportedVisualization } from "@/shared/player";
import { canvasEngineUrl, pythonAssetsUrl } from "@/shared/site";
import { ConnectedWorker } from "@/shared/worker";
import type { SnippetWorker } from "@/live/worker";

/**
 * Runs snippets one at a time, in the order they were requested.
 */
class SnippetRunner {
    #worker: ConnectedWorker<SnippetWorker> | undefined;

    /**
     * Runs `source` and returns the visualization that `source` saved. Calls `report` with what the worker is doing.
     */
    run(source: string, report: (text: string) => void): Promise<ExportedVisualization> {
        this.#worker ??= new ConnectedWorker(new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }));
        const snippet = { source, assetsUrl: pythonAssetsUrl(), engineUrl: canvasEngineUrl() };
        const run = this.#worker.call((worker) => worker.run(snippet, proxy(report)));
        return run.then((exported) => new ExportedVisualization(exported));
    }
}

export const snippetRunner = new SnippetRunner();
