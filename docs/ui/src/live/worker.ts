import { expose } from "comlink";
import { labExport } from "@/shared/python";

interface Snippet {
    readonly source: string;
    readonly assetsUrl: string;
    readonly engineUrl: string;
}

/**
 * The Python function `export_snippet` of the `lab` package.
 */
interface ExportSnippet {
    /**
     * Runs `source` and returns the exported visualization that `source` saved, which loads the canvas engine from
     * `engine_url`.
     */
    callKwargs(source: string, options: { engine_url: string }): Promise<string>;
}

const loadExportSnippet = labExport<ExportSnippet>("export_snippet");
let queue: Promise<unknown> = Promise.resolve();

const snippetWorker = {
    /**
     * Runs a snippet after the snippets requested before, and returns the exported visualization that the snippet
     * saved. `report` receives status texts.
     */
    run(snippet: Snippet, report: (text: string) => void): Promise<string> {
        const exported = queue.then(() => runInTurn(snippet, report));
        queue = exported.catch(() => undefined);
        return exported;
    },
};

/**
 * The snippet runner that `live/worker.ts` exposes.
 */
export type SnippetWorker = typeof snippetWorker;

expose(snippetWorker);

async function runInTurn({ source, assetsUrl, engineUrl }: Snippet, report: (text: string) => void): Promise<string> {
    const exportSnippet = await loadExportSnippet({ assetsUrl, report });
    report("Running");
    return exportSnippet.callKwargs(source, { engine_url: engineUrl });
}
