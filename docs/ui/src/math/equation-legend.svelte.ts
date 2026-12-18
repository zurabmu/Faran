import { formulaOf, type LegendSymbol, symbolsIn } from "@/math/content";
import { highlight, occurrencesOf } from "@/math/occurrences";
import { LegendSelection } from "@/math/selection.svelte";

/**
 * The legend of an `/// equation` block: its symbols, which one is shown, and the highlight of
 * the shown symbol where it occurs in the formula. Create it while a component initializes,
 * after the formula is typeset.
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
        const isOutside = !event.composedPath().includes(this.host);
        if (isOutside) this.selection.clear();
    }
}
