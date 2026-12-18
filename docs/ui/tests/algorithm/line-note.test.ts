import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LineNote, NO_NOTE } from "@/algorithm/line-note.svelte";

describe("line note", () => {
    beforeEach(() => {
        vi.useFakeTimers();
    });

    afterEach(() => {
        vi.useRealTimers();
    });

    it("shows the note of a line as soon as the pointer reaches the line", () => {
        const note = new LineNote({ close: 100, move: 50 });

        note.point(3);

        expect(note.shown).toBe(3);
    });

    it("moves to another line that the pointer reaches only after the move delay", () => {
        const note = new LineNote({ close: 100, move: 50 });
        note.point(3);

        note.point(4);
        vi.advanceTimersByTime(49);
        const before = note.shown;
        vi.advanceTimersByTime(1);

        expect([before, note.shown]).toEqual([3, 4]);
    });

    it("closes after the close delay when the pointer leaves the line", () => {
        const note = new LineNote({ close: 100, move: 50 });
        note.point(3);

        note.leave();
        vi.advanceTimersByTime(99);
        const before = note.shown;
        vi.advanceTimersByTime(1);

        expect([before, note.shown]).toEqual([3, NO_NOTE]);
    });

    it("stays while the pointer is inside the note", () => {
        const note = new LineNote({ close: 100, move: 50 });
        note.point(3);

        note.leave();
        note.stay();
        vi.advanceTimersByTime(1000);

        expect(note.shown).toBe(3);
    });

    it("stays open after a click on the line until a second click", () => {
        const note = new LineNote({ close: 100, move: 50 });

        note.toggle(3);
        note.leave();
        vi.advanceTimersByTime(1000);
        const kept = note.shown;
        note.toggle(3);

        expect([kept, note.shown]).toEqual([3, NO_NOTE]);
    });

    it("does not move to other lines that the pointer reaches while it is kept open", () => {
        const note = new LineNote({ close: 100, move: 50 });
        note.toggle(3);

        note.point(4);
        vi.advanceTimersByTime(1000);

        expect(note.shown).toBe(3);
    });

    it("moves to another line that gets the focus, even when it is kept open", () => {
        const note = new LineNote({ close: 100, move: 50 });
        note.toggle(3);

        note.focus(4);

        expect([note.shown, note.isKept]).toEqual([4, false]);
    });
});
