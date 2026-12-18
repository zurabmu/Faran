import { describe, expect, it } from "vitest";
import { Outline } from "@/algorithm/outline";
import { barsBeside, shownRows, steps } from "@test/dsl/algorithm";

describe("algorithm outline", () => {
    it("indents the body of a line but not the lines of a stage", () => {
        const outline = new Outline([steps.line("1", steps.line("2")), steps.stage(steps.line("3", steps.line("4")))]);

        expect(outline.rows.map((row) => row.indent)).toEqual([0, 1, 0, 0, 1]);
    });

    it("hides the rows nested in a folded row", () => {
        const outline = new Outline([steps.line("1", steps.line("2", steps.line("3"))), steps.line("4")]);

        expect(shownRows(outline, new Set([0]))).toEqual(["1", "4"]);
    });

    it("marks a stage with a bar from its name to its last shown row", () => {
        const outline = new Outline([steps.stage(steps.line("1", steps.line("2")), steps.line("3")), steps.line("4")]);

        expect(barsBeside(outline, new Set())).toEqual(["┬", "│", "│", "┴", " "]);
        expect(barsBeside(outline, new Set([0]))).toEqual(["╵", " "]);
    });

    it("gives each level of nested stages a bar, outermost first", () => {
        const outline = new Outline([steps.stage(steps.line("1"), steps.stage(steps.line("2")), steps.stage(steps.line("3")))]);

        expect(barsBeside(outline, new Set())).toEqual(["┬ ", "│ ", "│┬", "│┴", "│┬", "┴┴"]);
    });

    it("counts the lines nested in a row without the stages", () => {
        const outline = new Outline([steps.line("1", steps.stage(steps.line("2"), steps.line("3")))]);

        expect(outline.linesIn(0)).toBe(2);
    });

    it("moves Down and Up between shown rows, past the rows of a folded body", () => {
        const outline = new Outline([steps.line("1", steps.line("2")), steps.line("3")]);
        const folded = new Set([0]);

        expect(outline.focusTarget(0, "ArrowDown", folded)).toBe(2);
        expect(outline.focusTarget(2, "ArrowUp", folded)).toBe(0);
    });

    it("moves Right into the body of an unfolded row and Left to the enclosing row", () => {
        const outline = new Outline([steps.line("1", steps.line("2"))]);

        expect(outline.focusTarget(0, "ArrowRight", new Set())).toBe(1);
        expect(outline.focusTarget(1, "ArrowLeft", new Set())).toBe(0);
    });

    it("folds an unfolded row with Left and unfolds a folded row with Right", () => {
        const outline = new Outline([steps.line("1", steps.line("2")), steps.line("3")]);

        expect(outline.foldsWith(0, "ArrowLeft", new Set())).toBe(true);
        expect(outline.foldsWith(0, "ArrowRight", new Set([0]))).toBe(true);
        expect(outline.foldsWith(0, "ArrowRight", new Set())).toBe(false);
        expect(outline.foldsWith(2, "ArrowLeft", new Set())).toBe(false);
    });

    it("finds the row of a line by the id that links to it", () => {
        const outline = new Outline([steps.line("1", steps.stage(steps.linked("2", "line-gains")))]);

        expect(outline.indexOf("line-gains")).toBe(2);
    });
});
