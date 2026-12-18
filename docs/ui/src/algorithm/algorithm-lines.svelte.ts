import type { Attachment } from "svelte/attachments";
import { tick } from "svelte";
import { prefersReducedMotion } from "svelte/motion";
import { SvelteSet } from "svelte/reactivity";
import { LineNote, NO_NOTE, type NoteDelays } from "@/algorithm/line-note.svelte";
import { type Bar, NO_ROW, Outline } from "@/algorithm/outline";
import { type NotePlacement, notePlacement } from "@/algorithm/placement";
import type { Step, StepControls } from "@/algorithm/steps";
import type { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
import { listen, stopAll } from "@/shared/dom/events";
import { linkedElement } from "@/shared/dom/linked";
import { whenResized } from "@/shared/dom/visibility";
import { required } from "@/shared/required";

const KEYS_THAT_MOVE = new Set(["ArrowDown", "ArrowUp", "Home", "End", "ArrowRight", "ArrowLeft"]);
const KEYS_THAT_ACTIVATE = new Set(["Enter", " "]);
const ARRIVAL_FLASH = { keyframes: [{ backgroundColor: "rgba(240, 138, 106, 0.28)" }, { backgroundColor: "transparent" }], duration: 1200 };

/**
 * The lines of an `/// algorithm` block: which rows are folded, which row has the focus, which
 * note is shown, and what the reader's pointer, keys and links do to them.
 */
export class AlgorithmLines implements StepControls {
    readonly outline: Outline;
    readonly folded = new SvelteSet<number>();
    readonly note: LineNote;
    readonly #symbols: AlgorithmSymbols;
    readonly #rows = new Map<number, HTMLElement>();
    readonly #textBoxes = new Map<number, HTMLElement>();
    #focused = $state(0);

    constructor({ steps, symbols, delays }: { steps: readonly Step[]; symbols: AlgorithmSymbols; delays: NoteDelays }) {
        this.outline = new Outline(steps);
        this.#symbols = symbols;
        this.note = new LineNote(delays);
    }

    /**
     * The index of the row that the Tab key reaches.
     */
    get focused(): number {
        return this.#focused;
    }

    isShown(index: number): boolean {
        return this.outline.isShown(index, this.folded);
    }

    barsOf(index: number): Bar[] {
        return this.outline.barsOf(index, this.folded);
    }

    /**
     * Whether the row at `index` is dimmed because a symbol is shown that neither the row
     * nor the folded body of the row holds.
     */
    isDimmed(index: number): boolean {
        const isMarked = this.#symbols.holdsShown(index) || this.hidesShown(index);
        return !this.#symbols.selection.isEmpty && !isMarked && this.note.shown !== index;
    }

    /**
     * Whether the row at `index` is folded and its body holds the shown symbol.
     */
    hidesShown(index: number): boolean {
        return this.folded.has(index) && this.outline.bodyOf(index).some((row) => this.#symbols.holdsShown(row.index));
    }

    /**
     * Returns an attachment that keeps the row element at `index`.
     */
    keepRow(index: number): Attachment<HTMLElement> {
        return (element) => {
            this.#rows.set(index, element);
            return () => this.#rows.delete(index);
        };
    }

    /**
     * Returns an attachment that keeps the element around the text of the row at `index`, which
     * the note must not cover.
     */
    keepTextBox(index: number): Attachment<HTMLElement> {
        return (element) => {
            this.#textBoxes.set(index, element);
            return () => this.#textBoxes.delete(index);
        };
    }

    point(index: number, event: PointerEvent): void {
        if (event.pointerType === "mouse" && this.outline.row(index).step.note.length > 0) this.note.point(index);
    }

    leave(event: PointerEvent): void {
        if (event.pointerType === "mouse") this.note.leave();
    }

    focus(index: number): void {
        this.#focused = index;
        if (this.outline.row(index).step.note.length > 0) this.note.focus(index);
        else this.note.close();
    }

    click(index: number, event: MouseEvent): void {
        const clickedLink = event.target instanceof Element && event.target.closest("a") !== null;
        if (!clickedLink) this.outline.row(index).step.activate(this, index);
    }

    /**
     * Moves the focus, folds and unfolds rows, and opens notes by the keys of a tree.
     */
    press(event: KeyboardEvent): void {
        const index = this.#focused;
        if (KEYS_THAT_ACTIVATE.has(event.key)) this.outline.row(index).step.activate(this, index);
        else if (this.outline.foldsWith(index, event.key, this.folded)) this.toggleFold(index);
        else if (KEYS_THAT_MOVE.has(event.key)) this.#focusRow(this.outline.focusTarget(index, event.key, this.folded));
        else return;
        event.preventDefault();
    }

    /**
     * Folds or unfolds the row at `index` without doing what a click on the row does, and
     * makes the row the one that the keys act on.
     */
    clickFold(index: number, event: MouseEvent): void {
        event.stopPropagation();
        this.#focused = index;
        this.toggleFold(index);
    }

    toggleNote(index: number): void {
        this.note.toggle(index);
    }

    toggleFold(index: number): void {
        if (this.folded.has(index)) this.folded.delete(index);
        else this.folded.add(index);
        if (this.note.shown !== NO_NOTE && !this.isShown(this.note.shown)) this.note.close();
        if (!this.isShown(this.#focused)) this.#focusRow(index);
    }

    /**
     * Closes the note when the pointer goes down outside the rows and the note.
     */
    closeOutside(event: PointerEvent): void {
        const rows = new Set<EventTarget>(this.#rows.values());
        const isInside = event.composedPath().some((target) => rows.has(target) || isNote(target));
        if (!isInside) this.note.close();
    }

    /**
     * Closes the note when the reader presses Escape. The row of the note gets the focus when
     * the focus was inside the note.
     */
    closeOnEscape(event: KeyboardEvent): void {
        if (event.key !== "Escape" || this.note.shown === NO_NOTE) return;
        const shown = this.note.shown;
        const focusWasInNote = event.composedPath().some(isNote);
        this.note.close();
        if (focusWasInNote) this.#focusRow(shown);
    }

    /**
     * Shows the line that the address links to, now and whenever the address changes or a
     * link to the line in the address is clicked again.
     */
    readonly followLinks: Attachment<HTMLElement> = () => {
        void this.#showLinked();
        return stopAll([
            listen(window, "hashchange", () => void this.#showLinked(), {}),
            listen(document, "click", (event) => this.#followClickedLink(event), {}),
        ]);
    };

    /**
     * Returns an attachment that places its note element next to the row of the shown note,
     * and again whenever the algorithm changes size.
     */
    placeNote(): Attachment<HTMLElement> {
        return (note) => {
            const algorithm = required(note, "the note of a line").ancestor<HTMLElement>(".algorithm", "an algorithm");
            const place = (): void => applyPlacement(note, this.#placementOf(note, algorithm));
            queueMicrotask(place);
            return whenResized(algorithm, place);
        };
    }

    #placementOf(note: HTMLElement, algorithm: HTMLElement): NotePlacement {
        const index = this.note.shown;
        note.style.width = "";
        return notePlacement({
            algorithm: algorithm.getBoundingClientRect(),
            line: this.#element(this.#rows, index).getBoundingClientRect(),
            text: this.#element(this.#textBoxes, index).getBoundingClientRect(),
            texts: [...this.#textBoxes].filter(([row]) => this.isShown(row)).map(([, content]) => content.getBoundingClientRect()),
            width: note.offsetWidth,
            heightAt: (width) => {
                note.style.width = `${width}px`;
                return note.offsetHeight;
            },
            viewportHeight: window.innerHeight,
        });
    }

    async #showLinked(): Promise<void> {
        const index = this.outline.indexOf(linkedElement()?.id ?? "");
        if (index === NO_ROW) return;
        for (const ancestor of this.outline.ancestorsOf(index)) this.folded.delete(ancestor);
        this.#focused = index;
        this.note.keep(index);
        await tick();
        const row = this.#element(this.#rows, index);
        row.focus({ preventScroll: true });
        row.scrollIntoView({ block: "center" });
        if (!prefersReducedMotion.current) row.animate(ARRIVAL_FLASH.keyframes, ARRIVAL_FLASH.duration);
    }

    #followClickedLink(event: MouseEvent): void {
        const link = event.composedPath().find((target) => target instanceof HTMLAnchorElement);
        const linksToAddress = link instanceof HTMLAnchorElement && link.hash !== "" && link.hash === window.location.hash;
        if (linksToAddress) void this.#showLinked();
    }

    #focusRow(index: number): void {
        this.#focused = index;
        this.#rows.get(index)?.focus();
    }

    #element(elements: ReadonlyMap<number, HTMLElement>, index: number): HTMLElement {
        const element = elements.get(index);
        if (element === undefined) throw new Error(`Expected the row at index ${index} to be shown, but it is not.`);
        return element;
    }
}

function isNote(target: EventTarget): boolean {
    return target instanceof Element && target.matches(".line-note");
}

function applyPlacement(note: HTMLElement, { left, top, width }: NotePlacement): void {
    note.style.left = `${left}px`;
    note.style.top = `${top}px`;
    note.style.width = `${width}px`;
}
