import type { Step } from "@/algorithm/steps";

/**
 * The parent of the rows at the top of an outline.
 */
export const NO_ROW = -1;

/**
 * A step at its place in the outline of an algorithm.
 */
export interface Row {
    readonly index: number;
    readonly step: Step;

    /**
     * How many steps enclose the step.
     */
    readonly level: number;

    /**
     * How many lines enclose the step, which is the number of guides before its content.
     */
    readonly indent: number;

    /**
     * The index of the row of the enclosing step, or `NO_ROW` at the top.
     */
    readonly parent: number;

    /**
     * The index after the last row nested in this row.
     */
    readonly end: number;

    /**
     * The indices of the rows of the stages that the step belongs to, outermost first.
     */
    readonly stages: readonly number[];
}

/**
 * The bar of one stage level next to the number of a row.
 */
export interface Bar {
    /**
     * Whether the row belongs to a stage of the level.
     */
    readonly marks: boolean;

    /**
     * Whether the row is the first row of the stage.
     */
    readonly starts: boolean;

    /**
     * Whether the row is the last shown row of the stage.
     */
    readonly ends: boolean;
}

interface Placement {
    readonly level: number;
    readonly indent: number;
    readonly parent: number;
    readonly stages: readonly number[];
    readonly start: number;
}

/**
 * The rows of an algorithm, in order. The methods that take `folded` skip the rows inside the
 * rows whose indices `folded` holds.
 */
export class Outline {
    readonly rows: readonly Row[];

    /**
     * The number of levels of nested stages.
     */
    readonly stageLevels: number;

    constructor(steps: readonly Step[]) {
        this.rows = rowsOf(steps, { level: 0, indent: 0, parent: NO_ROW, stages: [], start: 0 });
        this.stageLevels = Math.max(0, ...this.rows.map((row) => row.stages.length));
    }

    /**
     * Returns the row at `index`. Throws when the outline has no such row.
     */
    row(index: number): Row {
        const row = this.rows[index];
        if (row === undefined) throw new Error(`Expected a row at index ${index}, but the outline has ${this.rows.length} rows.`);
        return row;
    }

    /**
     * Returns the index of the row with the id `id`, or `NO_ROW` when no row has it.
     */
    indexOf(id: string): number {
        return id === "" ? NO_ROW : this.rows.findIndex((row) => row.step.id === id);
    }

    hasBody(index: number): boolean {
        return this.row(index).end > index + 1;
    }

    /**
     * Returns the indices of the rows that enclose the row at `index`, innermost first.
     */
    ancestorsOf(index: number): number[] {
        const ancestors: number[] = [];
        for (let parent = this.row(index).parent; parent !== NO_ROW; parent = this.row(parent).parent) ancestors.push(parent);
        return ancestors;
    }

    /**
     * Returns the number of lines in the body of the row at `index`.
     */
    linesIn(index: number): number {
        return this.bodyOf(index).filter((row) => row.step.number !== "").length;
    }

    isShown(index: number, folded: ReadonlySet<number>): boolean {
        return !this.ancestorsOf(index).some((ancestor) => folded.has(ancestor));
    }

    shown(folded: ReadonlySet<number>): Row[] {
        return this.rows.filter((row) => this.isShown(row.index, folded));
    }

    /**
     * Returns the bars of the stage levels next to the number of the row at `index`, outermost
     * first.
     */
    barsOf(index: number, folded: ReadonlySet<number>): Bar[] {
        const { stages } = this.row(index);
        return Array.from({ length: this.stageLevels }, (_, level) => {
            const stage = stages[level];
            if (stage === undefined) return { marks: false, starts: false, ends: false };
            const shownRows = [this.row(stage), ...this.bodyOf(stage)].filter((row) => this.isShown(row.index, folded));
            return { marks: true, starts: stage === index, ends: shownRows.at(-1)?.index === index };
        });
    }

    /**
     * Returns the index of the row that `key` moves the focus to from the row at `index`, or
     * `index` when the key moves nowhere. Right moves into the body of a row, and Left moves
     * to the enclosing row.
     */
    focusTarget(index: number, key: string, folded: ReadonlySet<number>): number {
        const shown = this.shown(folded).map((row) => row.index);
        const position = shown.indexOf(index);
        const { parent } = this.row(index);
        const targets: Record<string, number | undefined> = {
            ArrowDown: shown[position + 1],
            ArrowUp: shown[position - 1],
            Home: shown[0],
            End: shown.at(-1),
            ArrowRight: this.hasBody(index) && !folded.has(index) ? index + 1 : undefined,
            ArrowLeft: parent === NO_ROW ? undefined : parent,
        };
        return targets[key] ?? index;
    }

    /**
     * Whether `key` folds or unfolds the row at `index` instead of moving the focus: Right
     * unfolds a folded row, and Left folds an unfolded one.
     */
    foldsWith(index: number, key: string, folded: ReadonlySet<number>): boolean {
        if (!this.hasBody(index)) return false;
        return folded.has(index) ? key === "ArrowRight" : key === "ArrowLeft";
    }

    /**
     * Returns the rows nested in the row at `index`.
     */
    bodyOf(index: number): readonly Row[] {
        return this.rows.slice(index + 1, this.row(index).end);
    }
}

function rowsOf(steps: readonly Step[], placement: Placement): Row[] {
    const rows: Row[] = [];
    for (const step of steps) {
        const index = placement.start + rows.length;
        const stages = step.stagesWith(placement.stages, index);
        const nested = rowsOf(step.steps, {
            level: placement.level + 1,
            indent: step.indentInside(placement.indent),
            parent: index,
            stages,
            start: index + 1,
        });
        rows.push({ index, step, level: placement.level, indent: placement.indent, parent: placement.parent, end: index + 1 + nested.length, stages }, ...nested);
    }
    return rows;
}
