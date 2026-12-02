<script lang="ts">
    import uPlotStyles from "uplot/dist/uPlot.min.css?raw";
    import type { Chart, Frame, Row } from "@engine/data";
    import ChartFigure from "@engine/player/ChartFigure.svelte";
    import { chartGroupsOf } from "@engine/player/charts";
    import { format } from "@engine/player/format";

    let { rows, charts, frames, index, seek }: { rows: readonly Row[]; charts: readonly Chart[]; frames: readonly Frame[]; index: number; seek: (index: number) => void } = $props();

    function valueWithUnit(row: Row): string {
        const value = format.value(row.value);
        const hasUnit = row.unit !== "";
        return hasUnit ? `${value} ${row.unit}` : value;
    }
</script>

<aside class="side">
    {@html `<style>${uPlotStyles}</style>`}
    <table>
        <tbody>
            {#each rows as row (row.label)}
                <tr>
                    <td>{row.label}</td>
                    <td>{valueWithUnit(row)}</td>
                </tr>
            {/each}
        </tbody>
    </table>
    {#each chartGroupsOf(charts) as group}
        {#if group.name !== undefined}
            <h3>{group.name}</h3>
        {/if}
        {#each group.charts as { chart, chartIndex } (chart.id)}
            <ChartFigure {chart} {chartIndex} {frames} {index} {seek} />
        {/each}
    {/each}
</aside>

<style>
    .side {
        display: flex;
        flex-direction: column;
        gap: 0.9rem;
        min-height: 0;
        padding: 0.8rem 0.9rem;
        overflow-y: auto;
        border-left: 1px solid var(--rule);
        background: var(--surface);
    }

    table {
        width: 100%;
        border-collapse: collapse;
        font-variant-numeric: tabular-nums;
    }

    td {
        padding: 0.15rem 0;
    }

    h3 {
        margin: 0.3rem 0 -0.4rem;
        padding-top: 0.6rem;
        border-top: 1px solid var(--rule);
        font-size: 13px;
        font-weight: 600;
    }

    td:first-child {
        color: var(--muted);
    }

    td:last-child {
        text-align: right;
    }

    @container faran-player (max-width: 40rem) {
        .side {
            border-left: none;
            border-top: 1px solid var(--rule);
        }
    }
</style>
