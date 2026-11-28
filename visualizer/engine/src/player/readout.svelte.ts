import type { Chart, Frame } from "@engine/animation";
import { sampleOf } from "@engine/player/charts";
import { formatValue } from "@engine/player/format";
import { cssColor } from "@engine/style";

/**
 * The number of one chart line at a step, formatted, with the CSS color of the line.
 */
export interface LineReading {
    readonly name: string;
    readonly value: string;
    readonly color: string;
}

/**
 * The chart, the frames whose samples it plots, and the position of the chart's samples in a frame.
 */
export interface ChartSamples {
    readonly chart: Chart;
    readonly chartIndex: number;
    readonly frames: readonly Frame[];
}

/**
 * The numbers of a chart's lines at the frame under the pointer. It has no readings while the
 * pointer is off the chart.
 */
export class ChartReadout {
    step = $state(0);
    readings: readonly LineReading[] = $state([]);

    constructor(private readonly samples: () => ChartSamples) {}

    /**
     * Reads the frame at `index`.
     */
    hover(index: number): void {
        const { chart, chartIndex, frames } = this.samples();
        const frame = frames[index];
        const isOverFrame = frame !== undefined;
        if (!isOverFrame) return this.leave();
        this.step = frame.step;
        this.readings = chart.lines.map((line, lineIndex) => ({
            name: line.name,
            value: formatValue(sampleOf(frame, { chartIndex, lineIndex })),
            color: cssColor(line.style.color),
        }));
    }

    leave(): void {
        this.readings = [];
    }
}
