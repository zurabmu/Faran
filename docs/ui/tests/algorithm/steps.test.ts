import { describe, expect, it } from "vitest";
import { type StepControls, steps } from "@/algorithm/steps";
import { algorithm } from "@test/dsl/algorithm";

describe("algorithm steps", () => {
    it("adds an indent level inside a line but not inside a stage", () => {
        expect([algorithm.line("1").indentInside(2), algorithm.stage("A").indentInside(2)]).toEqual([3, 2]);
    });

    it("counts the stage levels as the deepest nesting of stages", () => {
        const top = algorithm.line("1", algorithm.stage("A", algorithm.line("2")), algorithm.stage("B", algorithm.stage("C", algorithm.line("3"))));

        expect(steps.stageLevelsIn(top)).toBe(2);
    });

    it("counts the lines nested in a step without the stages", () => {
        const loop = algorithm.line("1", algorithm.stage("A", algorithm.line("2"), algorithm.line("3", algorithm.line("4"))));

        expect(steps.linesIn(loop)).toBe(3);
    });

    it("asks the controls to toggle the fold of a selected stage and to clear the selection", () => {
        const actions: string[] = [];
        const controls: StepControls = { toggleFold: (step) => actions.push(`toggle ${step.value}`), deselect: () => actions.push("deselect") };

        algorithm.stage("A", algorithm.line("1")).select(controls);

        expect(actions).toEqual(["toggle A", "deselect"]);
    });
});
