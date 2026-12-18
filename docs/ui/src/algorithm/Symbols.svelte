<script lang="ts">
    import type { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
    import SymbolButton from "@/math/SymbolButton.svelte";
    import SymbolNotes from "@/math/SymbolNotes.svelte";

    let { symbols }: { symbols: AlgorithmSymbols } = $props();
</script>

<div class="symbols">
    <span class="label">Input</span>
    <div class="buttons" role="group" aria-label="Input">
        {#each symbols.inputs as symbol, index (index)}
            <SymbolButton {symbol} {index} selection={symbols.selection} />
        {/each}
    </div>
    <span class="label">Output</span>
    <div class="buttons" role="group" aria-label="Output">
        {#each symbols.outputs as symbol, index (index)}
            <SymbolButton {symbol} index={symbols.inputs.length + index} selection={symbols.selection} />
        {/each}
    </div>
</div>
<SymbolNotes symbols={symbols.all} selection={symbols.selection} hint="Hover, tap or focus a symbol to see what it stands for, or a line to see what it does." />

<style>
    .symbols {
        display: grid;
        grid-template-columns: auto minmax(0, 1fr);
        gap: 0.5rem 0.9rem;
        align-items: center;
        margin-top: 0.6rem;
    }

    .label {
        color: var(--faran-text-faint, #a59cb5);
        font-size: 0.9em;
    }

    .buttons {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
    }
</style>
