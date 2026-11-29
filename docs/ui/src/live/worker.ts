import type { VisualizationData } from "@engine/data";
import { decode } from "@engine/decode";
import { expose } from "comlink";
import { labExport } from "@/shared/python";

type RunSnippet = (source: string) => Promise<string>;

const loadRunSnippet = labExport<RunSnippet>("run_snippet");
let queue: Promise<unknown> = Promise.resolve();

const snippetWorker = {
    /**
     * Runs a snippet after the snippets requested before, and returns the visualization that the snippet saved.
     * `report` receives status texts.
     */
    run({ source, assetsUrl }: { source: string; assetsUrl: string }, report: (text: string) => void): Promise<VisualizationData> {
        const visualization = queue.then(() => runInTurn({ source, assetsUrl }, report));
        queue = visualization.catch(() => undefined);
        return visualization;
    },
};

/**
 * The snippet runner that `live/worker.ts` exposes.
 */
export type SnippetWorker = typeof snippetWorker;

expose(snippetWorker);

async function runInTurn({ source, assetsUrl }: { source: string; assetsUrl: string }, report: (text: string) => void): Promise<VisualizationData> {
    const runSnippet = await loadRunSnippet({ assetsUrl, report });
    report("Running");
    return decode.data(await runSnippet(source));
}
