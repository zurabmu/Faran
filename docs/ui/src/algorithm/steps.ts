import { required } from "@/shared/required";

/**
 * What the rows of an algorithm can do when the reader clicks one or presses Enter on it.
 */
export interface StepControls {
    /**
     * Opens the note of the row at `index` and keeps it open, or closes it when it is kept open.
     */
    toggleNote(index: number): void;

    /**
     * Folds the body of the row at `index`, or unfolds it.
     */
    toggleFold(index: number): void;
}

/**
 * A line of an algorithm, or a stage that names the lines nested in it.
 */
export interface Step {
    /**
     * The number of the line, or an empty string for a stage.
     */
    readonly number: string;

    /**
     * The id that links to the line point to, or an empty string when the step has none.
     */
    readonly id: string;

    /**
     * The nodes that the row of the step shows.
     */
    readonly content: readonly Node[];

    /**
     * The nodes of the note of the line, or none.
     */
    readonly note: readonly Node[];

    /**
     * The steps nested in this step: the body of a loop or a branch, or the lines of a stage.
     */
    readonly steps: readonly Step[];

    /**
     * The class that styles the row of the step.
     */
    readonly rowClass: string;

    /**
     * Returns the indices of the stage rows that this step and its nested steps belong to,
     * given the stages around this step and the index of its row.
     */
    stagesWith(stages: readonly number[], index: number): readonly number[];

    /**
     * Returns how many lines enclose the nested steps, given how many enclose this step.
     */
    indentInside(indent: number): number;

    /**
     * Does what clicking the row of the step at `index` does.
     */
    activate(controls: StepControls, index: number): void;
}

/**
 * Reads the steps of the `/// algorithm` block inside `host`, in order.
 */
export function stepsOf(host: HTMLElement): Step[] {
    const lines = required(host, `the algorithm ${host.id}`).child(':scope > [slot="lines"]', "a numbered list of lines");
    return stepsIn(lines, host.id);
}

/**
 * Creates a line with its number, the id that links to it, the nodes of its text and its note,
 * and the steps in its body.
 */
export function line({ number, id, content, note, steps }: { number: string; id: string; content: readonly Node[]; note: readonly Node[]; steps: readonly Step[] }): Step {
    return {
        number,
        id,
        content,
        note,
        steps,
        rowClass: "line",
        stagesWith: (stages) => stages,
        indentInside: (indent) => indent + 1,
        activate: (controls, index) => {
            if (note.length > 0) controls.toggleNote(index);
        },
    };
}

/**
 * Creates a stage with the nodes of its name and the steps that it names.
 */
export function stage({ name, steps }: { name: readonly Node[]; steps: readonly Step[] }): Step {
    return {
        number: "",
        id: "",
        content: name,
        note: [],
        steps,
        rowClass: "stage",
        stagesWith: (stages, index) => [...stages, index],
        indentInside: (indent) => indent,
        activate: (controls, index) => controls.toggleFold(index),
    };
}

function stepsIn(list: Element, algorithm: string): Step[] {
    return [...list.children].map((item) => (item.hasAttribute("stage") ? stageOf(item, algorithm) : lineOf(item, algorithm)));
}

function lineOf(item: Element, algorithm: string): Step {
    const number = item.getAttribute("number");
    if (number === null) throw new Error(`Expected every line of the algorithm ${algorithm} to have a number, but "${item.textContent}" has none.`);
    const head = required(item, `line ${number} of the algorithm ${algorithm}`).child(":scope > p:first-child", "a paragraph with the line");
    const note = [...item.children].filter((child) => child !== head && child.tagName !== "OL");
    return line({ number, id: item.id, content: [...head.childNodes], note, steps: nestedSteps(item, algorithm) });
}

function stageOf(item: Element, algorithm: string): Step {
    const name = required(item, `a stage of the algorithm ${algorithm}`).child(":scope > p:first-child > em", "its name in italics");
    return stage({ name: [...name.childNodes], steps: nestedSteps(item, algorithm) });
}

function nestedSteps(item: Element, algorithm: string): Step[] {
    const body = item.querySelector(":scope > ol");
    return body === null ? [] : stepsIn(body, algorithm);
}
