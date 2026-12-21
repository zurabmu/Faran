<script lang="ts">
    import { mergeProps } from "@zag-js/svelte";
    import type { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
    import type { AlgorithmTree } from "@/algorithm/algorithm-tree.svelte";
    import type { LineNote } from "@/algorithm/line-note.svelte";
    import { type Step, steps } from "@/algorithm/steps";
    import Icon from "@/shared/Icon.svelte";
    import { icons } from "@/shared/icons";

    let {
        step,
        indexPath,
        indent,
        tree,
        note,
        symbols,
    }: { step: Step; indexPath: readonly number[]; indent: number; tree: AlgorithmTree; note: LineNote; symbols: AlgorithmSymbols } = $props();

    const folded = $derived(tree.isFolded(step));
    const isNoted = $derived(note.isOpenAt(step));
    const hiddenLines = $derived(steps.linesIn(step));
</script>

<div
    {...mergeProps(note.triggerProps(step), tree.rowProps(step, indexPath))}
    class="row {step.rowClass}"
    class:pointed={isNoted && !note.isKept}
    class:kept={isNoted && note.isKept}
    class:dimmed={symbols.isDimmed(step, { folded, noted: isNoted })}
    aria-describedby={isNoted ? note.contentId : undefined}
    {@attach tree.keepRow(step)}
>
    <span class="number">{step.number}</span>
    <span></span>
    {#if steps.hasBody(step)}
        <span class="fold" {...tree.foldProps(step, indexPath)} aria-label={folded ? "Unfold" : "Fold"}>
            <Icon path={icons.chevron} />
        </span>
    {:else}
        <span></span>
    {/if}
    <span class="body">
        {#each { length: indent }, guide (guide)}
            <span class="guide"></span>
        {/each}
        <span class="content">
            <span>
                <span class="text" {@attach tree.passLinkClicks} {@attach symbols.showText(step)}></span>
                {#if folded}
                    <span class="hidden-lines" class:hides-shown={symbols.bodyContainsShown(step)} {...tree.foldProps(step, indexPath)}>
                        {hiddenLines === 1 ? "1 line" : `${hiddenLines} lines`}
                    </span>
                {/if}
            </span>
        </span>
    </span>
</div>

<style>
    .row {
        display: grid;
        grid-template-columns: var(--number-width) calc(var(--stage-levels) * var(--bar-width)) 1.6em minmax(0, 1fr);
        outline: none;
        cursor: pointer;
        transition:
            background-color 0.12s,
            opacity 0.15s;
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

    .fold {
        display: flex;
        align-items: flex-start;
        justify-content: center;
        padding: 0.55em 0 0;
        color: var(--faran-text-faint, #a59cb5);
        cursor: pointer;
    }

    .fold:hover {
        color: var(--faran-text, #f1ecf4);
    }

    .fold :global(.icon) {
        transition: transform 0.15s;
    }

    .fold[data-state="closed"] :global(.icon) {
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
            grid-template-columns: var(--number-width) calc(var(--stage-levels) * var(--bar-width)) 2.6em minmax(0, 1fr);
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
