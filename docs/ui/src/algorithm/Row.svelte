<script lang="ts">
    import type { AlgorithmLines } from "@/algorithm/algorithm-lines.svelte";
    import type { Row } from "@/algorithm/outline";
    import type { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
    import Icon from "@/shared/Icon.svelte";
    import { icons } from "@/shared/icons";

    let { row, lines, symbols }: { row: Row; lines: AlgorithmLines; symbols: AlgorithmSymbols } = $props();

    const hasBody = $derived(lines.outline.hasBody(row.index));
    const isFolded = $derived(lines.folded.has(row.index));
    const isNoted = $derived(lines.note.shown === row.index);
    const hiddenLines = $derived(lines.outline.linesIn(row.index));
</script>

<li
    class="row {row.step.rowClass}"
    class:pointed={isNoted && !lines.note.isKept}
    class:kept={isNoted && lines.note.isKept}
    class:dimmed={lines.isDimmed(row.index)}
    role="treeitem"
    aria-level={row.level + 1}
    aria-expanded={hasBody ? !isFolded : undefined}
    aria-selected={isNoted}
    aria-describedby={isNoted ? "line-note" : undefined}
    hidden={!lines.isShown(row.index)}
    tabindex={lines.focused === row.index ? 0 : -1}
    onpointerenter={(event) => lines.point(row.index, event)}
    onpointerleave={(event) => lines.leave(event)}
    onfocus={() => lines.focus(row.index)}
    onclick={(event) => lines.click(row.index, event)}
    onkeydown={(event) => lines.press(event)}
    {@attach lines.keepRow(row.index)}
>
    <span class="number">{row.step.number}</span>
    <span class="bars">
        {#each lines.barsOf(row.index) as bar, level (level)}
            <span class="bar" class:marks={bar.marks} class:starts={bar.starts} class:ends={bar.ends}></span>
        {/each}
    </span>
    {#if hasBody}
        <button class="fold" type="button" tabindex="-1" aria-label={isFolded ? "Unfold" : "Fold"} onclick={(event) => lines.clickFold(row.index, event)}>
            <Icon path={icons.chevron} />
        </button>
    {:else}
        <span></span>
    {/if}
    <span class="body">
        {#each { length: row.indent }, guide (guide)}
            <span class="guide"></span>
        {/each}
        <span class="content">
            <span {@attach lines.keepTextBox(row.index)}>
                <span class="text" {@attach symbols.showText(row.index, row.step.content)}></span>
                {#if isFolded}
                    <button class="hidden-lines" class:hides-shown={lines.hidesShown(row.index)} type="button" tabindex="-1" onclick={(event) => lines.clickFold(row.index, event)}>
                        {hiddenLines === 1 ? "1 line" : `${hiddenLines} lines`}
                    </button>
                {/if}
            </span>
        </span>
    </span>
</li>

<style>
    .row {
        display: grid;
        grid-template-columns: 2.6em auto 1.6em minmax(0, 1fr);
        outline: none;
        cursor: pointer;
        transition:
            background-color 0.12s,
            opacity 0.15s;
    }

    .row[hidden] {
        display: none;
    }

    .row:hover {
        background-color: rgba(127, 131, 240, 0.07);
    }

    .row.pointed {
        background-color: var(--faran-end-wash, rgba(127, 131, 240, 0.14));
    }

    .row.kept {
        background-color: var(--faran-end-wash, rgba(127, 131, 240, 0.14));
        box-shadow: inset 2px 0 0 var(--faran-end, #7f83f0);
    }

    .row:focus-visible {
        box-shadow: inset 0 0 0 2px var(--faran-end-text, #a3a6ff);
    }

    .row.dimmed {
        opacity: 0.4;
    }

    .number {
        padding: 0.3em 0.45em 0.3em 0;
        color: var(--faran-text-faint, #a59cb5);
        font-size: 0.88em;
        line-height: 1.85;
        text-align: right;
        font-variant-numeric: tabular-nums;
    }

    .bars {
        display: flex;
    }

    .bar {
        position: relative;
        width: 0.55em;
    }

    .bar.marks::after {
        position: absolute;
        top: 0;
        bottom: 0;
        left: 0.15em;
        width: 2px;
        background-color: rgba(127, 131, 240, 0.5);
        content: "";
    }

    .bar.starts::after {
        top: 0.8em;
        border-radius: 1px 1px 0 0;
    }

    .bar.ends::after {
        bottom: 0.45em;
        border-radius: 0 0 1px 1px;
    }

    .fold {
        display: flex;
        align-items: flex-start;
        justify-content: center;
        padding: 0.55em 0 0;
        border: none;
        background: none;
        color: var(--faran-text-faint, #a59cb5);
        cursor: pointer;
    }

    .fold:hover {
        color: var(--faran-text, #f1ecf4);
    }

    .fold :global(.icon) {
        transition: transform 0.15s;
    }

    .row[aria-expanded="false"] .fold :global(.icon) {
        transform: rotate(-90deg);
    }

    .body {
        display: flex;
        align-items: stretch;
    }

    .guide {
        flex: none;
        width: 1.3em;
        margin-left: 0.3em;
        border-left: 1px solid var(--faran-rule-strong, #3e3650);
    }

    .content {
        flex: 1;
        min-width: 0;
        padding: 0.3em 0.9rem 0.3em 0;
        line-height: 1.55;
    }

    .text :global(strong) {
        color: var(--faran-code-function, #b9bbff);
        font-weight: 700;
    }

    .text :global(.katex) {
        font-size: 1.08em;
    }

    .text :global(a) {
        color: var(--faran-end-text, #a3a6ff);
        text-decoration: none;
    }

    .text :global(a:hover) {
        text-decoration: underline;
    }

    .text :global(.is-highlighted) {
        color: var(--faran-start-text, #ffa487);
    }

    .stage .content {
        padding: 0.5em 0.9rem 0.15em 0;
        line-height: 1.4;
    }

    .stage .text {
        color: var(--faran-text-muted, #b8afc6);
        font-size: 0.86em;
        font-weight: 600;
    }

    .stage .text :global(a) {
        color: inherit;
    }

    .stage .text :global(a:hover) {
        color: var(--faran-end-text, #a3a6ff);
    }

    .hidden-lines {
        margin-left: 0.6em;
        padding: 0 0.5em;
        border: 1px solid var(--faran-rule-strong, #3e3650);
        border-radius: 2px;
        background-color: var(--faran-bg, #0f0d17);
        color: var(--faran-text-faint, #a59cb5);
        font: inherit;
        font-size: 0.82em;
        cursor: pointer;
    }

    .hidden-lines.hides-shown {
        border-color: var(--faran-start-text, #ffa487);
        color: var(--faran-start-text, #ffa487);
    }

    .hidden-lines:hover {
        color: var(--faran-text, #f1ecf4);
    }

    @media (pointer: coarse) {
        .row {
            grid-template-columns: 2.4em auto 2.6em minmax(0, 1fr);
        }

        .number,
        .content {
            padding-block: 0.55em;
        }

        .fold {
            padding-top: 0.85em;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .row,
        .fold :global(.icon) {
            transition: none;
        }
    }
</style>
