<script lang="ts">
    import type { EquationLegend } from "@/math/equation-legend.svelte";
    import SymbolButton from "@/math/SymbolButton.svelte";
    import SymbolNotes from "@/math/SymbolNotes.svelte";

    let { legend }: { legend: EquationLegend } = $props();
</script>

<div class="legend">
    <div class="symbols" role="group" aria-label="Symbols">
        {#each legend.symbols as symbol, index (index)}
            <SymbolButton {symbol} {index} selection={legend.selection} />
        {/each}
    </div>
    <SymbolNotes symbols={legend.symbols} selection={legend.selection} hint="Hover, tap or focus a symbol to see what it stands for." />
</div>

<style>
    .legend {
        padding: 0.7rem 1.2rem 0.8rem;
        border-top: 1px solid var(--faran-rule, #2b2636);
    }

    .symbols {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
    }
</style>
