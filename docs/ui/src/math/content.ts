import { required } from "@/shared/required";

/**
 * A symbol in the legend of an equation, or an input or output of an algorithm.
 */
export interface LegendSymbol {
    /**
     * The typeset notation of the symbol.
     */
    readonly notation: Element;

    /**
     * The TeX source of the notation.
     */
    readonly source: string;

    /**
     * The nodes of the description of the symbol, starting with the notation.
     */
    readonly note: readonly Node[];

    /**
     * The ID of the element that shows the note of the symbol.
     */
    readonly noteId: string;
}

/**
 * Returns the display formula that an `/// equation` block holds inside `host`.
 */
export function formulaOf(host: HTMLElement): Element {
    return required(host, `the equation ${host.id}`).child(':scope > [slot="formula"]', "a display formula");
}

/**
 * Returns the symbols in the list that `host` holds in `slot`, in order. Errors call `host`
 * `owner`, such as "the equation equation-mpc".
 */
export function symbolsIn(host: HTMLElement, { slot, owner }: { slot: string; owner: string }): LegendSymbol[] {
    return [...host.querySelectorAll(`:scope > [slot="${slot}"] > li`)].map((item, index) => symbolOf(item, { owner, noteId: `note-${slot}-${index}` }));
}

function symbolOf(item: Element, { owner, noteId }: { owner: string; noteId: string }): LegendSymbol {
    const symbol = required(item, `the symbol "${item.textContent}" of ${owner}`);
    const notation = symbol.child(":scope > .arithmatex:first-child", "inline math at the start of the symbol");
    const source = symbol.child('annotation[encoding="application/x-tex"]', "the TeX source that KaTeX keeps in typeset math");
    return { notation, source: (source.textContent ?? "").trim(), note: [...item.childNodes], noteId };
}
