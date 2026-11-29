import type { Frame, VisualizationData } from "@engine/data";

/**
 * Reads the visualization data and frames that the canvas renderer of `faran_visualizer` encodes.
 */
export const decode = {
    /**
     * Returns the visualization data of a saved visualization, with all of its frames. Fails when
     * `visualization` holds no visualization data.
     */
    data(visualization: string): VisualizationData {
        const [data, ...frames] = visualization.split("\n").filter((line) => line.trim() !== "");
        if (data === undefined) throw new Error("Expected visualization data before the frames, but the text is empty.");
        return { ...withoutFrames(data), frames: frames.map((frame) => decode.frame(frame)) };
    },

    /**
     * Returns the visualization data encoded in `data`, with the one frame encoded in `frame`.
     */
    dataWithFrame({ data, frame }: { data: string; frame: string }): VisualizationData {
        return { ...withoutFrames(data), frames: [decode.frame(frame)] };
    },

    /**
     * Returns the frame encoded in `frame`.
     */
    frame(frame: string): Frame {
        return JSON.parse(frame) as Frame;
    },
};

function withoutFrames(data: string): Omit<VisualizationData, "frames"> {
    return JSON.parse(data) as Omit<VisualizationData, "frames">;
}
