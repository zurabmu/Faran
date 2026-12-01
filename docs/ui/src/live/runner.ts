import { proxy } from "comlink";
import { canvasEngineUrl, pythonAssetsUrl } from "@/shared/site";
import { ConnectedWorker } from "@/shared/worker";
import type { SnippetWorker } from "@/live/worker";

/**
 * Runs snippets one at a time, in the order they were requested.
 */
class SnippetRunner {
    #worker: ConnectedWorker<SnippetWorker> | undefined;

    /**
     * Runs `source` and returns the HTML page of the visualization that `source` saved. Calls `report` with what the
     * worker is doing.
     */
    run(source: string, report: (text: string) => void): Promise<string> {
        this.#worker ??= new ConnectedWorker(new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }));
        const snippet = { source, assetsUrl: pythonAssetsUrl(), engineUrl: canvasEngineUrl() };
        return this.#worker.call((worker) => worker.run(snippet, proxy(report)));
    }
}

export const snippetRunner = new SnippetRunner();
