import type { Outline } from "@/algorithm/outline";
import { line, type Step, stage } from "@/algorithm/steps";

/**
 * Builds the steps of an algorithm with empty texts and notes.
 */
export const steps = {
    line: (number: string, ...body: Step[]): Step => line({ number, id: "", content: [], note: [], steps: body }),
    linked: (number: string, id: string): Step => line({ number, id, content: [], note: [], steps: [] }),
    stage: (...body: Step[]): Step => stage({ name: [], steps: body }),
};

/**
 * Returns the number of each shown row of `outline`, with "stage" for a stage.
 */
export function shownRows(outline: Outline, folded: ReadonlySet<number>): string[] {
    return outline.shown(folded).map((row) => row.step.number || "stage");
}

/**
 * Returns the bars next to each shown row of `outline`, one character per stage level: "┬"
 * where a stage starts, "┴" where it ends, "╵" where it starts and ends, "│" between, and " "
 * where the row belongs to no stage of the level.
 */
export function barsBeside(outline: Outline, folded: ReadonlySet<number>): string[] {
    return outline.shown(folded).map((row) =>
        outline
            .barsOf(row.index, folded)
            .map(({ marks, starts, ends }) => (!marks ? " " : starts && ends ? "╵" : starts ? "┬" : ends ? "┴" : "│"))
            .join(""),
    );
}
