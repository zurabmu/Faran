import { formulaOf, type LegendSymbol, symbolsIn } from "@/math/content";
import { highlight, type Occurrences, occurrencesIn } from "@/math/occurrences";
import { LegendSelection } from "@/math/selection.svelte";
import { isOutside } from "@/shared/dom/events";

/**
 * The legend of an `/// equation` block: the symbols of the equation, which symbol is shown, and
 * the highlight of the shown symbol where the symbol occurs in the formula. Typeset the formula
 * first, and create the legend while the `<script>` block of a Svelte component runs, not later in
 * an event handler or a callback.
 */
export class EquationLegend {
    readonly symbols: readonly LegendSymbol[];
    readonly selection = new LegendSelection();
    readonly #occurrences: Occurrences;

    constructor(private readonly host: HTMLElement) {
        const formula = formulaOf(host);
        this.symbols = symbolsIn(host, { slot: "symbols", owner: `the equation ${host.id}` });
        this.#occurrences = occurrencesIn({ formula, symbols: this.symbols });
        $effect(() => highlight(this.#occurrences, this.selection));
    }

    /**
     * Clears the selection when the pointer goes down outside the equation.
     */
    clearOutside(event: PointerEvent): void {
        if (isOutside(event, this.host)) this.selection.clear();
    }
}
