/**
 * Visualization data and frames as the canvas renderer of `faran_visualizer` encodes them. Values
 * the test does not care about get defaults.
 */
export const encoded = {
    /**
     * A saved visualization with one frame for each of `steps`.
     */
    visualization({ steps }: { steps: readonly number[] }): string {
        return [encoded.data(), ...steps.map((step) => encoded.frame({ step }))].join("\n");
    },

    /**
     * Visualization data without frames.
     */
    data(): string {
        return JSON.stringify({ timeStepSize: 0.1, backgroundColor: [0, 0, 0, 255], background: [], region: { kind: "fitted" }, charts: [], legend: [] });
    },

    /**
     * A frame of `step` with nothing in it.
     */
    frame({ step }: { step: number }): string {
        return JSON.stringify({ step, renderings: [], info: [], samples: [] });
    },
};
