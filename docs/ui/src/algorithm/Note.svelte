<script lang="ts">
    import type { AlgorithmLines } from "@/algorithm/algorithm-lines.svelte";
    import { copiesOf } from "@/shared/dom/copies";
    import IconButton from "@/shared/IconButton.svelte";
    import { icons } from "@/shared/icons";

    let { lines, index }: { lines: AlgorithmLines; index: number } = $props();

    const step = $derived(lines.outline.row(index).step);
</script>

<div
    class="line-note"
    class:kept={lines.note.isKept}
    id="line-note"
    role="note"
    onpointerenter={() => lines.note.stay()}
    onpointerleave={(event) => lines.leave(event)}
    {@attach lines.placeNote()}
>
    <div class="head">
        <span>Line {step.number}</span>
        {#if lines.note.isKept}
            <IconButton class="close" label="Close the note" icon={icons.close} onclick={() => lines.note.close()} />
        {/if}
    </div>
    <div class="body" {@attach copiesOf(step.note)}></div>
</div>

<style>
    .line-note {
        position: absolute;
        z-index: 5;
        box-sizing: border-box;
        width: min(22rem, calc(100% - 24px));
        padding: 0.7rem 1rem 0.85rem;
        border: 1px solid var(--faran-rule-strong, #3e3650);
        border-left: 2px solid var(--faran-end, #7f83f0);
        border-radius: 2px;
        background-color: var(--faran-raised, #1f1b2a);
        box-shadow: 0 0.8rem 2rem rgba(4, 3, 8, 0.55);
        font-size: 0.92em;
        line-height: 1.5;
        animation: open 0.25s var(--faran-ease-water, ease-out) both;
    }

    .head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        min-height: 1.6em;
        margin-bottom: 0.2em;
        color: var(--faran-text-faint, #a59cb5);
        font-size: 0.9em;
    }

    .head :global(.close) {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 1.9em;
        height: 1.9em;
        margin: -0.4em -0.6em -0.4em 0;
        border: none;
        border-radius: 2px;
        background: none;
        color: var(--faran-text-faint, #a59cb5);
        cursor: pointer;
    }

    .head :global(.close:hover) {
        background-color: var(--faran-rule, #2b2636);
        color: var(--faran-text, #f1ecf4);
    }

    .head :global(.close:focus-visible) {
        outline: 2px solid var(--faran-end-text, #a3a6ff);
    }

    .body {
        color: var(--faran-text, #f1ecf4);
    }

    .body :global(p) {
        margin: 0;
    }

    .body :global(p + p) {
        margin-top: 0.5em;
    }

    .body :global(a) {
        color: var(--faran-end-text, #a3a6ff);
        text-decoration: none;
    }

    .body :global(a:hover) {
        text-decoration: underline;
    }

    .body :global(.katex) {
        font-size: 1.05em;
    }

    @keyframes open {
        from {
            opacity: 0;
            transform: translateY(-3px);
        }
    }

    @media (pointer: coarse) {
        .head :global(.close) {
            width: 2.75rem;
            height: 2.75rem;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .line-note {
            animation: none;
        }
    }
</style>
