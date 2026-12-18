/**
 * The value of `LineNote.shown` while no note is shown.
 */
export const NO_NOTE = -1;

/**
 * The delays of a line note in milliseconds: how long the note stays after the pointer leaves
 * it, and how long it takes to move to another line that the pointer reaches.
 */
export interface NoteDelays {
    readonly close: number;
    readonly move: number;
}

/**
 * Tracks which line of an algorithm shows its note: the line that is kept open by a click, or
 * else the line under the pointer or with the focus.
 */
export class LineNote {
    #pointed = $state(NO_NOTE);
    #kept = $state(NO_NOTE);
    #cancel = (): void => {};

    constructor(private readonly delays: NoteDelays) {}

    /**
     * The index of the line whose note is shown, or `NO_NOTE`.
     */
    get shown(): number {
        return this.#kept === NO_NOTE ? this.#pointed : this.#kept;
    }

    get isKept(): boolean {
        return this.#kept !== NO_NOTE;
    }

    /**
     * Shows the note of the line at `index` when the pointer reaches the line. While another
     * note is shown, the note moves after a delay, so that the pointer can cross other lines
     * on its way into the note. Does nothing while a note is kept open.
     */
    point(index: number): void {
        this.#cancel();
        if (this.isKept) return;
        if (this.#pointed === NO_NOTE || this.#pointed === index) this.#pointed = index;
        else this.#later(this.delays.move, () => (this.#pointed = index));
    }

    /**
     * Hides the shown note after a delay, when the pointer leaves the line or the note.
     */
    leave(): void {
        this.#later(this.delays.close, () => (this.#pointed = NO_NOTE));
    }

    /**
     * Keeps the shown note while the pointer is inside it.
     */
    stay(): void {
        this.#cancel();
    }

    /**
     * Shows the note of the line at `index` at once, when the line gets the focus. A note that
     * is kept open on another line closes.
     */
    focus(index: number): void {
        this.#cancel();
        if (this.#kept !== index) this.#kept = NO_NOTE;
        this.#pointed = index;
    }

    /**
     * Keeps the note of the line at `index` open, or closes it when it is kept open.
     */
    toggle(index: number): void {
        if (this.#kept === index) this.close();
        else this.keep(index);
    }

    keep(index: number): void {
        this.#cancel();
        this.#kept = index;
        this.#pointed = NO_NOTE;
    }

    close(): void {
        this.#cancel();
        this.#kept = NO_NOTE;
        this.#pointed = NO_NOTE;
    }

    #later(delay: number, action: () => void): void {
        this.#cancel();
        const timer = setTimeout(action, delay);
        this.#cancel = () => clearTimeout(timer);
    }
}
