import type { Attachment } from "svelte/attachments";
import { untrack } from "svelte";
import { SvelteMap } from "svelte/reactivity";
import { type Step, steps } from "@/algorithm/steps";
import { type LegendSymbol, symbolsIn } from "@/math/content";
import { highlight, occurrencesOf } from "@/math/occurrences";
import { LegendSelection } from "@/math/selection.svelte";
import { copiesOf } from "@/shared/dom/copies";
import { isOutside } from "@/shared/dom/events";

/**
 * The inputs and outputs of an `/// algorithm` block, which symbol is shown, and where the
 * shown symbol occurs in the lines. Create the symbols while a component initializes, after the
 * math of the block is typeset.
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
    readonly #occurrences = new SvelteMap<string, readonly (readonly Element[])[]>();

    constructor(private readonly host: HTMLElement) {
        const owner = `the algorithm ${host.id}`;
        this.inputs = symbolsIn(host, { slot: "inputs", owner });
        this.outputs = symbolsIn(host, { slot: "outputs", owner });
        this.all = [...this.inputs, ...this.outputs];
    }

    /**
     * Returns an attachment that fills the element with copies of the text of `step`, and finds
     * the symbols in the copies.
     */
    showText(step: Step): Attachment<HTMLElement> {
        return (element) => {
            copiesOf(step.content)(element);
            const occurrences = this.all.map(({ notation }) => occurrencesOf({ formula: element, notation }));
            this.#occurrences.set(step.value, occurrences);
            untrack(() => highlight(occurrences, this.selection.shown));
        };
    }

    /**
     * Whether the row of `step` is dimmed because a symbol is shown that neither the row nor the
     * folded body of the row holds, while the note of the row is not open.
     */
    isDimmed(step: Step, { folded, noted }: { folded: boolean; noted: boolean }): boolean {
        return !this.selection.isEmpty && !noted && !this.#holdsShown(step) && !(folded && this.bodyHoldsShown(step));
    }

    /**
     * Whether the body of `step` holds the shown symbol.
     */
    bodyHoldsShown(step: Step): boolean {
        return steps.nestedIn(step).some((nested) => this.#holdsShown(nested));
    }

    /**
     * Highlights the shown symbol in the text of every row. Call the method in an effect, so that the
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
        if (isOutside(event, this.host)) this.selection.clear();
    }

    #holdsShown(step: Step): boolean {
        const atoms = this.#occurrences.get(step.value)?.[this.selection.shown] ?? [];
        return atoms.length > 0;
    }
}
