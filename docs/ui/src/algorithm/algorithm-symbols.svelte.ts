import type { Attachment } from "svelte/attachments";
import { untrack } from "svelte";
import { SvelteMap } from "svelte/reactivity";
import { type Step, steps } from "@/algorithm/steps";
import { type LegendSymbol, symbolsIn } from "@/math/content";
import { highlight, type Occurrences, occurrencesIn, shownAtomsIn } from "@/math/occurrences";
import { LegendSelection } from "@/math/selection.svelte";
import { copiesOf } from "@/shared/dom/copies";
import { isOutside } from "@/shared/dom/events";

/**
 * The inputs and outputs of an `/// algorithm` block, which symbol is shown, and where the
 * shown symbol occurs in the lines.
 */
export class AlgorithmSymbols {
    readonly inputs: readonly LegendSymbol[];
    readonly outputs: readonly LegendSymbol[];

    /**
     * The inputs followed by the outputs.
     */
    readonly all: readonly LegendSymbol[];
    readonly selection = new LegendSelection();
    readonly #occurrences = new SvelteMap<string, Occurrences>();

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
            const occurrences = occurrencesIn({ formula: element, symbols: this.all });
            this.#occurrences.set(step.value, occurrences);
            untrack(() => highlight(occurrences, this.selection));
            return () => {
                if (this.#occurrences.get(step.value) === occurrences) this.#occurrences.delete(step.value);
            };
        };
    }

    /**
     * Whether the row of `step` is dimmed because a symbol is shown that neither the row nor the
     * folded body of the row contains, while the note of the row is not open.
     */
    isDimmed(step: Step, { folded, noted }: { folded: boolean; noted: boolean }): boolean {
        return !this.selection.isEmpty && !noted && !this.#containsShown(step) && !(folded && this.bodyContainsShown(step));
    }

    /**
     * Whether the body of `step` contains the shown symbol.
     */
    bodyContainsShown(step: Step): boolean {
        return steps.nestedIn(step).some((nested) => this.#containsShown(nested));
    }

    /**
     * Highlights the shown symbol in the text of every row. Call the method in an effect, so that the
     * highlight follows the selection.
     */
    highlightShown(): void {
        for (const occurrences of this.#occurrences.values()) highlight(occurrences, this.selection);
    }

    /**
     * Clears the selection when the pointer goes down outside the algorithm.
     */
    clearOutside(event: PointerEvent): void {
        if (isOutside(event, this.host)) this.selection.clear();
    }

    #containsShown(step: Step): boolean {
        const occurrences = this.#occurrences.get(step.value);
        return occurrences !== undefined && shownAtomsIn(occurrences, this.selection).length > 0;
    }
}
