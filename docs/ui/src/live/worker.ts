import { expose } from "comlink";
import { labExport } from "@/shared/python";

interface Snippet {
    readonly source: string;
    readonly assetsUrl: string;
    readonly engineUrl: string;
}

interface SnippetPage {
    callKwargs(source: string, options: { engine_url: string }): Promise<string>;
}

const loadSnippetPage = labExport<SnippetPage>("snippet_page");
let queue: Promise<unknown> = Promise.resolve();

const snippetWorker = {
    /**
     * Runs a snippet after the snippets requested before, and returns the HTML page of the visualization that the
     * snippet saved. `report` receives status texts.
     */
    run(snippet: Snippet, report: (text: string) => void): Promise<string> {
        const page = queue.then(() => runInTurn(snippet, report));
        queue = page.catch(() => undefined);
        return page;
    },
};

/**
 * The snippet runner that `live/worker.ts` exposes.
 */
export type SnippetWorker = typeof snippetWorker;

expose(snippetWorker);

async function runInTurn({ source, assetsUrl, engineUrl }: Snippet, report: (text: string) => void): Promise<string> {
    const snippetPage = await loadSnippetPage({ assetsUrl, report });
    report("Running");
    return snippetPage.callKwargs(source, { engine_url: engineUrl });
}
