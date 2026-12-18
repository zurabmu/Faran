import { formulaOf, type LegendSymbol, symbolsIn } from "@/math/content";
import { highlight, occurrencesOf } from "@/math/occurrences";
import { LegendSelection } from "@/math/selection.svelte";
import { isOutside } from "@/shared/dom/events";

/**
 * The legend of an `/// equation` block: the symbols of the equation, which symbol is shown, and
 * the highlight of the shown symbol where the symbol occurs in the formula. Create the legend
 * while a component initializes, after the formula is typeset.
 */
export class EquationLegend {
    readonly symbols: readonly LegendSymbol[];
    readonly selection = new LegendSelection();
    readonly #occurrences: readonly (readonly Element[])[];

    constructor(private readonly host: HTMLElement) {
        const formula = formulaOf(host);
        this.symbols = symbolsIn(host, { slot: "symbols", owner: `the equation ${host.id}` });
        this.#occurrences = this.symbols.map(({ notation }) => occurrencesOf({ formula, notation }));
        $effect(() => highlight(this.#occurrences, this.selection.shown));
    }

    /**
     * Clears the selection when the pointer goes down outside the equation.
     */
    clearOutside(event: PointerEvent): void {
        if (isOutside(event, this.host)) this.selection.clear();
    }
}
