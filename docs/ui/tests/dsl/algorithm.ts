import { type Step, steps } from "@/algorithm/steps";

/**
 * Builds the steps of an algorithm with empty texts and notes. The number of a line and the name
 * of a stage are the values of the steps.
 */
export const algorithm = {
    line: (number: string, ...body: Step[]): Step => steps.line({ value: number, number, id: "", content: [], note: [], steps: body }),
    stage: (name: string, ...body: Step[]): Step => steps.stage({ value: name, name: [], steps: body }),
};
