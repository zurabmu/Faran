import { required } from "@/shared/required";

/**
 * A symbol of an equation's legend: its typeset notation, its TeX source, and the nodes of the
 * sentence that says what it stands for, which start with the notation.
 */
export interface LegendSymbol {
    readonly notation: Element;
    readonly source: string;
    readonly note: readonly Node[];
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
    return [...host.querySelectorAll(`:scope > [slot="${slot}"] > li`)].map((item) => symbolOf(item, owner));
}

function symbolOf(item: Element, owner: string): LegendSymbol {
    const symbol = required(item, `the symbol "${item.textContent}" of ${owner}`);
    const notation = symbol.child(":scope > .arithmatex:first-child", "inline math at its start");
    const source = symbol.child('annotation[encoding="application/x-tex"]', "the TeX source that KaTeX keeps when it typesets");
    return { notation, source: (source.textContent ?? "").trim(), note: [...item.childNodes] };
}
