import uPlot from "uplot";
import type { Chart, ChartLine, Frame } from "@engine/data";
import type { SizeWatcher } from "@engine/size";
import { style } from "@engine/style";

const LINEAR_DISTRIBUTION = 1;
const LOG_DISTRIBUTION = 3;
const LABEL_FONT_SIZE = "10px";
const AXIS_SIZE = 34;

/**
 * The colors a chart draws its axes, grid and step cursor with, and the font of its labels.
 */
export interface ChartTheme {
    readonly axis: string;
    readonly grid: string;
    readonly label: string;
    readonly cursor: string;
    readonly font: string;
}

/**
 * What the pointer does on a chart, by the index of the frame it is at.
 */
export interface ChartPointer {
    hover(index: number): void;
    leave(): void;
    seek(index: number): void;
}

/**
 * A chart of every line over the steps of its frames, with a cursor at the shown frame. It fills
 * its container, reports the frame under the pointer to `pointer`, and seeks to the frame that a
 * press or a drag is at.
 */
export class ChartPlot {
    readonly #container: HTMLElement;
    readonly #plot: uPlot;
    readonly #stopWatchingSize: () => void;
    #steps: readonly number[] = [];
    #index = 0;

    constructor({ container, chart, theme, watchSize, pointer }: { container: HTMLElement; chart: Chart; theme: ChartTheme; watchSize: SizeWatcher; pointer: ChartPointer }) {
        this.#container = container;
        this.#plot = new uPlot(this.#options({ chart, theme, pointer }), [[], ...chart.lines.map(() => [])], container);
        this.#stopWatchingSize = watchSize(() => this.#fitContainer());
        this.#seekOnPress(pointer);
    }

    /**
     * Plots the samples of the chart at `chartIndex` in each of `frames`.
     */
    plot({ frames, chartIndex }: { frames: readonly Frame[]; chartIndex: number }): void {
        this.#steps = frames.map((frame) => frame.step);
        const lineIndices = Array.from({ length: this.#plot.series.length - 1 }, (_, lineIndex) => lineIndex);
        const lines = lineIndices.map((lineIndex) => frames.map((frame) => charts.sampleOf(frame, { chartIndex, lineIndex })));
        this.#plot.setData([[...this.#steps], ...lines]);
    }

    /**
     * Moves the cursor to the frame at `index`.
     */
    show(index: number): void {
        this.#index = index;
        this.#plot.redraw(false, false);
    }

    destroy(): void {
        this.#stopWatchingSize();
        this.#plot.destroy();
    }

    #options({ chart, theme, pointer }: { chart: Chart; theme: ChartTheme; pointer: ChartPointer }): uPlot.Options {
        const axis = axisStyle(theme);
        return {
            ...this.#containerSize(),
            legend: { show: false },
            cursor: { y: false, drag: { x: false, y: false, setScale: false } },
            scales: { x: { time: false }, y: { distr: chart.scale === "log" ? LOG_DISTRIBUTION : LINEAR_DISTRIBUTION } },
            axes: [{ ...axis, show: false }, axis],
            series: [{}, ...chart.lines.map(lineSeries)],
            plugins: [this.#cursorPlugin({ theme, pointer })],
        };
    }

    #cursorPlugin({ theme, pointer }: { theme: ChartTheme; pointer: ChartPointer }): uPlot.Plugin {
        return { hooks: { draw: (plot: uPlot) => this.#drawCursor(plot, theme.cursor), setCursor: (plot: uPlot) => reportHover(plot, pointer) } };
    }

    #fitContainer(): void {
        this.#plot.setSize(this.#containerSize());
    }

    #containerSize(): { width: number; height: number } {
        return { width: Math.max(1, this.#container.clientWidth), height: Math.max(1, this.#container.clientHeight) };
    }

    #drawCursor(plot: uPlot, color: string): void {
        const step = this.#steps[this.#index];
        const hasShownFrame = step !== undefined;
        if (!hasShownFrame) return;
        const x = plot.valToPos(step, "x", true);
        const { top, height } = plot.bbox;
        strokeLine(plot.ctx, { from: [x, top], to: [x, top + height], color, width: uPlot.pxRatio });
    }

    #seekOnPress(pointer: ChartPointer): void {
        this.#plot.over.addEventListener("pointerdown", (event) => this.#startSeeking(event, pointer));
        this.#plot.over.addEventListener("pointermove", (event) => this.#seekWhileDragging(event, pointer));
    }

    #startSeeking(event: PointerEvent, pointer: ChartPointer): void {
        this.#plot.over.setPointerCapture(event.pointerId);
        this.#seekAt(event, pointer);
    }

    #seekWhileDragging(event: PointerEvent, pointer: ChartPointer): void {
        const isDragging = this.#plot.over.hasPointerCapture(event.pointerId);
        if (isDragging) this.#seekAt(event, pointer);
    }

    #seekAt(event: PointerEvent, pointer: ChartPointer): void {
        pointer.seek(nearestIndex(this.#steps, this.#plot.posToVal(event.offsetX, "x")));
    }
}

/**
 * Reads the samples and the theme of the charts of the player.
 */
export const charts = {
    /**
     * Returns the sample of the chart line at `lineIndex` of the chart at `chartIndex` in the frame.
     * Fails when the frame has no such sample.
     */
    sampleOf(frame: Frame, { chartIndex, lineIndex }: { chartIndex: number; lineIndex: number }): number {
        const sample = frame.samples[chartIndex]?.[lineIndex];
        if (sample === undefined) throw new Error(`Expected the frame of step ${frame.step} to have a sample of line ${lineIndex} of chart ${chartIndex}, but it has none.`);
        return sample;
    },

    /**
     * Returns the chart theme from the custom properties that the player defines for `element`, and
     * from the font family of `element`.
     */
    themeOf(element: HTMLElement): ChartTheme {
        const colors = style.customPropertiesOf(element, { axis: "--rule-strong", grid: "--rule", label: "--faint", cursor: "--accent" });
        return { ...colors, font: `${LABEL_FONT_SIZE} ${getComputedStyle(element).fontFamily}` };
    },
};

/**
 * A chart of the side panel, and the index of the chart in the visualization data.
 */
export interface IndexedChart {
    readonly chart: Chart;
    readonly chartIndex: number;
}

/**
 * Consecutive charts of the side panel with the same group. The name is undefined for charts outside a
 * group.
 */
export interface ChartGroup {
    readonly name: string | undefined;
    readonly charts: readonly IndexedChart[];
}

/**
 * Returns the charts grouped by the group of each chart. The groups, and the charts in each group, are
 * in the order of `all`. Charts of the same group that are not consecutive are in separate groups.
 */
export function chartGroupsOf(all: readonly Chart[]): ChartGroup[] {
    const groups: { name: string | undefined; charts: IndexedChart[] }[] = [];
    all.forEach((chart, chartIndex) => {
        const last = groups.at(-1);
        const continuesGroup = last !== undefined && last.name === chart.group;
        if (continuesGroup) last.charts.push({ chart, chartIndex });
        else groups.push({ name: chart.group, charts: [{ chart, chartIndex }] });
    });
    return groups;
}

function nearestIndex(steps: readonly number[], step: number): number {
    const distances = steps.map((candidate) => Math.abs(candidate - step));
    return distances.indexOf(Math.min(...distances));
}

function axisStyle(theme: ChartTheme): uPlot.Axis {
    return {
        stroke: theme.label,
        grid: { stroke: theme.grid, width: 1 },
        ticks: { stroke: theme.axis, width: 1 },
        font: theme.font,
        size: AXIS_SIZE,
    };
}

function lineSeries(line: ChartLine): uPlot.Series {
    return {
        label: line.name,
        stroke: style.cssColor(line.style.color),
        width: line.style.width,
        dash: style.dashesFor(line.style.pattern, line.style.width),
        points: { show: false },
    };
}

function reportHover(plot: uPlot, pointer: ChartPointer): void {
    const index = plot.cursor.idx;
    const isOverChart = index !== null && index !== undefined;
    if (isOverChart) pointer.hover(index);
    else pointer.leave();
}

function strokeLine(
    context: CanvasRenderingContext2D,
    { from, to, color, width }: { from: [number, number]; to: [number, number]; color: string; width: number },
): void {
    context.save();
    context.strokeStyle = color;
    context.lineWidth = width;
    context.beginPath();
    context.moveTo(...from);
    context.lineTo(...to);
    context.stroke();
    context.restore();
}
