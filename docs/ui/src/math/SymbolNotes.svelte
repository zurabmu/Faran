<script lang="ts">
    import { copiesOf } from "@/shared/dom/copies";
    import type { LegendSymbol } from "@/math/content";
    import type { LegendSelection } from "@/math/selection.svelte";

    let { symbols, selection, hint }: { symbols: readonly LegendSymbol[]; selection: LegendSelection; hint: string } = $props();
</script>

<div class="notes">
    <p class="hint" hidden={!selection.isEmpty}>{hint}</p>
    {#each symbols as symbol (symbol.noteId)}
        <p class="note" id={symbol.noteId} hidden={!selection.isShown(symbol)} {@attach copiesOf(symbol.note)}></p>
    {/each}
</div>

<style>
    .notes {
        min-height: 1.65em;
        margin-top: 0.6rem;
        font-size: 0.9em;
    }

    .notes p {
        margin: 0;
    }

    .hint {
        color: var(--faran-text-faint, #a59cb5);
    }

    .note {
        color: var(--faran-text-muted, #c9c0d4);
    }

    .note :global(.katex) {
        color: var(--faran-text, #f1ecf4);
        font-size: 1.08em;
    }
</style>
