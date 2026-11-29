import type { Chart, Frame } from "@engine/data";
import { charts } from "@engine/player/charts";
import { format } from "@engine/player/format";
import { style } from "@engine/style";

/**
 * The sample of one chart line at a step, formatted, with the CSS color of the line.
 */
export interface LineReading {
    readonly name: string;
    readonly sample: string;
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
 * The samples of a chart's lines at the frame under the pointer. There are no readings while the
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
        this.readings = readingsOf(frame, { chart, chartIndex });
    }

    leave(): void {
        this.readings = [];
    }
}

function readingsOf(frame: Frame, { chart, chartIndex }: { chart: Chart; chartIndex: number }): LineReading[] {
    return chart.lines.map((line, lineIndex) => ({
        name: line.name,
        sample: format.value(charts.sampleOf(frame, { chartIndex, lineIndex })),
        color: style.cssColor(line.style.color),
    }));
}
