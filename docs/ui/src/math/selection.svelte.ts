import type { LegendSymbol } from "@/math/content";

/**
 * Tracks which symbol of a legend is shown: the hovered one, or else the selected one.
 */
export class LegendSelection {
    #hovered = $state.raw<LegendSymbol>();
    #selected = $state.raw<LegendSymbol>();

    get isEmpty(): boolean {
        return this.#shown === undefined;
    }

    isShown(symbol: LegendSymbol): boolean {
        return this.#shown === symbol;
    }

    hover(symbol: LegendSymbol): void {
        this.#hovered = symbol;
    }

    leave(): void {
        this.#hovered = undefined;
    }

    select(symbol: LegendSymbol): void {
        this.#selected = symbol;
    }

    clear(): void {
        this.#hovered = undefined;
        this.#selected = undefined;
    }

    get #shown(): LegendSymbol | undefined {
        return this.#hovered ?? this.#selected;
    }
}
