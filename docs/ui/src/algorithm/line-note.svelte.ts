import type { PositioningOptions } from "@zag-js/hover-card";
import type { AlgorithmTree } from "@/algorithm/algorithm-tree.svelte";
import type { Step } from "@/algorithm/steps";
import { HoverCard } from "@/shared/hover-card.svelte";

const GAP = 6;
const MARGIN = 12;
const POSITIONING: PositioningOptions = { placement: "bottom-end", strategy: "fixed", gutter: GAP, overflowPadding: MARGIN, flip: ["top-end"] };

/**
 * The note of a line of an algorithm. The note opens while the pointer or the focus is on the
 * line, and stays open while the tree keeps the line selected. Create the note while a component
 * initializes.
 */
export class LineNote {
    readonly hoverCard: HoverCard;
    readonly #id: string;
    readonly #tree: AlgorithmTree;
    #open = $state(false);
    #trigger = $state("");

    constructor({ id, tree }: { id: string; tree: AlgorithmTree }) {
        this.#id = id;
        this.#tree = tree;
        this.hoverCard = new HoverCard(() => ({
            id,
            positioning: POSITIONING,
            // The hover card also asks for the ID of a trigger without a value, which no row has.
            ids: { trigger: (value) => (value === undefined ? `${id}:trigger` : tree.rowIdOf(value)), content: contentIdOf(id) },
            open: this.isKept || this.#open,
            triggerValue: this.#trigger,
            onOpenChange: ({ open }) => {
                this.#open = open;
            },
            onTriggerValueChange: ({ value }) => {
                if (value === null || this.isKept) return;
                this.#trigger = value;
                this.#open = true;
            },
        }));
    }

    /**
     * The line whose note is open.
     */
    get line(): Step {
        const value = this.hoverCard.api.triggerValue;
        if (!this.hoverCard.api.open || value === null) throw new Error("Expected a note to be open, but none is.");
        return this.#tree.stepOf(value);
    }

    get isKept(): boolean {
        return this.#tree.selected.some(hasNote);
    }

    get contentId(): string {
        return contentIdOf(this.#id);
    }

    isOpenAt(step: Step): boolean {
        return this.hoverCard.api.open && this.hoverCard.api.triggerValue === step.value;
    }

    /**
     * Returns the props that open the note of `step` while the pointer or the focus is on the row,
     * or none when `step` has no note.
     */
    triggerProps(step: Step): ReturnType<HoverCard["api"]["getTriggerProps"]> {
        return hasNote(step) ? this.hoverCard.api.getTriggerProps({ value: step.value }) : {};
    }

    /**
     * Opens the note of `step` when the row of `step` gets the focus, or closes the note when
     * `step` has no note.
     */
    followFocus(step: Step): void {
        this.#trigger = step.value;
        this.#open = hasNote(step);
    }

    /**
     * Keeps the note of `step` open when the row of `step` is selected and `step` has a note.
     */
    followSelection(step: Step): void {
        if (hasNote(step)) this.#trigger = step.value;
    }

    close(): void {
        this.#tree.deselect();
    }

    /**
     * Closes the kept note when the pointer goes down outside the rows and the note.
     */
    closeOutside(event: PointerEvent): void {
        const isInside = this.#tree.happenedInside(event) || this.#happenedInNote(event);
        if (!isInside) this.close();
    }

    /**
     * Closes the kept note when the reader presses Escape. The row of the note gets the focus when
     * the focus was inside the note.
     */
    closeOnEscape(event: KeyboardEvent): void {
        if (event.key !== "Escape" || !this.isKept) return;
        const kept = this.#trigger;
        const focusWasInNote = this.#happenedInNote(event);
        this.close();
        if (focusWasInNote) this.#tree.api.focus(kept);
    }

    #happenedInNote(event: Event): boolean {
        return event.composedPath().some((target) => target instanceof Element && target.id === this.contentId);
    }
}

function hasNote(step: Step): boolean {
    return step.note.length > 0;
}

function contentIdOf(id: string): string {
    return `${id}:note`;
}
