import type { Attachment } from "svelte/attachments";
import { untrack } from "svelte";
import { SvelteMap } from "svelte/reactivity";
import { type LegendSymbol, symbolsIn } from "@/math/content";
import { highlight, occurrencesOf } from "@/math/occurrences";
import { LegendSelection } from "@/math/selection.svelte";
import { copiesOf } from "@/shared/dom/copies";

/**
 * The inputs and outputs of an `/// algorithm` block, which of them is shown, and where the
 * shown symbol occurs in the lines. Create it while a component initializes, after the math
 * of the block is typeset.
 */
export class AlgorithmSymbols {
    readonly inputs: readonly LegendSymbol[];
    readonly outputs: readonly LegendSymbol[];

    /**
     * The inputs followed by the outputs. The index of a symbol in this list is the index that
     * the selection uses.
     */
    readonly all: readonly LegendSymbol[];
    readonly selection = new LegendSelection();
    readonly #occurrences = new SvelteMap<number, readonly (readonly Element[])[]>();

    constructor(private readonly host: HTMLElement) {
        const owner = `the algorithm ${host.id}`;
        this.inputs = symbolsIn(host, { slot: "inputs", owner });
        this.outputs = symbolsIn(host, { slot: "outputs", owner });
        this.all = [...this.inputs, ...this.outputs];
    }

    /**
     * Returns an attachment that fills its element with copies of `nodes`, the text of the row
     * at `index`, and finds the symbols in them.
     */
    showText(index: number, nodes: readonly Node[]): Attachment<HTMLElement> {
        return (element) => {
            copiesOf(nodes)(element);
            const occurrences = this.all.map(({ notation }) => occurrencesOf({ formula: element, notation }));
            this.#occurrences.set(index, occurrences);
            untrack(() => highlight(occurrences, this.selection.shown));
        };
    }

    /**
     * Whether the text of the row at `index` holds the shown symbol.
     */
    holdsShown(index: number): boolean {
        const atoms = this.#occurrences.get(index)?.[this.selection.shown] ?? [];
        return atoms.length > 0;
    }

    /**
     * Highlights the shown symbol in the text of every row. Call it in an effect, so that the
     * highlight follows the selection.
     */
    highlightShown(): void {
        const { shown } = this.selection;
        for (const occurrences of this.#occurrences.values()) highlight(occurrences, shown);
    }

    /**
     * Clears the selection when the pointer goes down outside the algorithm.
     */
    clearOutside(event: PointerEvent): void {
        const isOutside = !event.composedPath().includes(this.host);
        if (isOutside) this.selection.clear();
    }
}
