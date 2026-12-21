import type { Backend } from "@/backends/choice.svelte";
import { required } from "@/shared/required";

/**
 * What a step can do to the tree of the algorithm when the reader selects the row of the step.
 */
export interface StepControls {
    /**
     * Folds or unfolds the body of `step`.
     */
    toggleFold(step: Step): void;

    /**
     * Clears the selection.
     */
    deselect(): void;
}

/**
 * A line of an algorithm, or a stage that groups lines under a name.
 */
export interface Step {
    /**
     * The value that identifies the step in the tree of the algorithm.
     */
    readonly value: string;

    /**
     * The number of the line, or an empty string for a stage.
     */
    readonly number: string;

    /**
     * The ID that the links to the line point to, or an empty string when the step has none.
     */
    readonly id: string;

    /**
     * The nodes of the text of the line, or of the name of the stage.
     */
    readonly content: readonly Node[];

    /**
     * The nodes of the note of the line, or none.
     */
    readonly note: readonly Node[];

    /**
     * The steps in the body of a loop or a branch, or the lines and substages of a stage.
     */
    readonly steps: readonly Step[];

    /**
     * The class that styles the row of the step.
     */
    readonly rowClass: string;

    /**
     * Returns the number of lines that enclose the steps in the body, given the number of lines
     * that enclose this step.
     */
    indentInside(indent: number): number;

    /**
     * Returns the number of stages that enclose the steps in the body, given the number of stages
     * that enclose this step.
     */
    stagesInside(stages: number): number;

    /**
     * Acts on the selection of the row of the step. A stage folds or unfolds the body of the stage
     * and clears the selection. A line keeps the selection.
     */
    select(controls: StepControls): void;
}

/**
 * Reads the steps of algorithms and measures the steps.
 */
export const steps = { read, hasBody, nestedIn, linesIn, stageLevelsIn };

/**
 * Reads the steps of the `/// algorithm` block inside `host` that are shown for `backend`. The
 * returned step contains the steps at the top of the algorithm and is not shown.
 */
function read(host: HTMLElement, backend: Backend): Step {
    const lines = required(host, `the algorithm ${host.id}`).child(':scope > [slot="lines"]', "a numbered list of lines");
    const top = stepsIn(lines, { algorithm: host.id, backend, values: counter() });
    return { value: "", number: "", id: "", content: [], note: [], steps: top, rowClass: "", indentInside: () => 0, stagesInside: () => 0, select: () => {} };
}

/**
 * Whether `step` contains other steps.
 */
function hasBody(step: Step): boolean {
    return step.steps.length > 0;
}

/**
 * Returns the steps nested in `step` at any depth, in order.
 */
function nestedIn(step: Step): Step[] {
    return step.steps.flatMap((nested) => [nested, ...nestedIn(nested)]);
}

/**
 * Returns the largest number of stages that enclose a step nested in `step`.
 */
function stageLevelsIn(step: Step): number {
    return deepestStages(step.steps, 0);
}

/**
 * Returns the number of lines nested in `step` at any depth, without the stages.
 */
function linesIn(step: Step): number {
    return nestedIn(step).filter((nested) => nested.number !== "").length;
}

function line({ value, number, id, content, note, steps }: { value: string; number: string; id: string; content: readonly Node[]; note: readonly Node[]; steps: readonly Step[] }): Step {
    return {
        value,
        number,
        id,
        content,
        note,
        steps,
        rowClass: "line",
        indentInside: (indent) => indent + 1,
        stagesInside: (stages) => stages,
        select: () => {},
    };
}

function stage({ value, name, steps }: { value: string; name: readonly Node[]; steps: readonly Step[] }): Step {
    const created: Step = {
        value,
        number: "",
        id: "",
        content: name,
        note: [],
        steps,
        rowClass: "stage",
        indentInside: (indent) => indent,
        stagesInside: (stages) => stages + 1,
        select: (controls) => {
            controls.toggleFold(created);
            controls.deselect();
        },
    };
    return created;
}

interface Reading {
    readonly algorithm: string;
    readonly backend: Backend;
    readonly values: () => string;
}

function stepsIn(list: Element, reading: Reading): Step[] {
    return [...list.children].flatMap((item) => shownStepsOf(item, reading));
}

function shownStepsOf(item: Element, reading: Reading): Step[] {
    if (item.hasAttribute("stage")) {
        const stage = stageOf(item, reading);
        return hasBody(stage) ? [stage] : [];
    }
    const number = item.getAttribute(numberAttributeOf(reading.backend));
    return number === null ? [] : [lineOf(item, number, reading)];
}

function numberAttributeOf(backend: Backend): string {
    return `number-${backend.toLowerCase()}`;
}

function lineOf(item: Element, number: string, reading: Reading): Step {
    const value = reading.values();
    const head = required(item, `line ${number} of the algorithm ${reading.algorithm}`).child(":scope > p:first-child", "a paragraph with the line");
    const note = [...item.children].filter((child) => child !== head && child.tagName !== "OL");
    return line({ value, number, id: item.id, content: [...head.childNodes], note, steps: nestedSteps(item, reading) });
}

function stageOf(item: Element, reading: Reading): Step {
    const value = reading.values();
    const name = required(item, `a stage of the algorithm ${reading.algorithm}`).child(":scope > p:first-child > em", "the name of the stage in italics");
    return stage({ value, name: [...name.childNodes], steps: nestedSteps(item, reading) });
}

function nestedSteps(item: Element, reading: Reading): Step[] {
    const body = item.querySelector(":scope > ol");
    return body === null ? [] : stepsIn(body, reading);
}

function deepestStages(steps: readonly Step[], stages: number): number {
    return Math.max(stages, ...steps.map((step) => deepestStages(step.steps, step.stagesInside(stages))));
}

function counter(): () => string {
    let next = 0;
    return () => String(next++);
}
