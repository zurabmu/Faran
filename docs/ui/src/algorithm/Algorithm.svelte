<svelte:options customElement={{ tag: "faran-algorithm", props: { number: { type: "String" }, name: { type: "String" } } }} />

<script lang="ts">
    import { AlgorithmLines } from "@/algorithm/algorithm-lines.svelte";
    import { NO_NOTE } from "@/algorithm/line-note.svelte";
    import Note from "@/algorithm/Note.svelte";
    import Row from "@/algorithm/Row.svelte";
    import { stepsOf } from "@/algorithm/steps";
    import Symbols from "@/algorithm/Symbols.svelte";
    import { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
    import { typesetMath } from "@/math/typeset";
    import { siteUrl } from "@/shared/site";

    let { number, name }: { number: string; name: string } = $props();

    const NOTE_DELAYS = { close: 160, move: 110 };

    const element = $host();
    typesetMath(element);
    const symbols = new AlgorithmSymbols(element);
    const lines = new AlgorithmLines({ steps: stepsOf(element), symbols, delays: NOTE_DELAYS });
    const katexStyles = siteUrl("assets/katex/katex.min.css").href;

    $effect(() => symbols.highlightShown());
</script>

<svelte:document
    onpointerdown={(event) => {
        symbols.clearOutside(event);
        lines.closeOutside(event);
    }}
    onkeydown={(event) => lines.closeOnEscape(event)}
/>

<link rel="stylesheet" href={katexStyles} />
<div class="algorithm" {@attach lines.followLinks}>
    <div class="head">
        <p class="caption"><span class="number">Algorithm {number}</span> <span class="name">{name}</span></p>
        <Symbols {symbols} />
    </div>
    <ol class="lines" role="tree" aria-label="Lines of algorithm {number}">
        {#each lines.outline.rows as row (row.index)}
            <Row {row} {lines} {symbols} />
        {/each}
    </ol>
    {#key lines.note.shown}
        {#if lines.note.shown !== NO_NOTE}
            <Note {lines} index={lines.note.shown} />
        {/if}
    {/key}
</div>

<style>
    :host {
        display: block;
        margin: 1.6em 0;
    }

    .algorithm {
        position: relative;
        border: 1px solid var(--faran-rule, #2b2636);
        border-radius: 2px;
        background-color: var(--faran-surface, #17141f);
    }

    .head {
        padding: 0.8rem 1.2rem 0.75rem;
        border-bottom: 1px solid var(--faran-rule, #2b2636);
    }

    .caption {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6em;
        align-items: baseline;
        margin: 0;
    }

    .number {
        color: var(--faran-text-muted, #b8afc6);
        font-variant-numeric: tabular-nums;
    }

    .name {
        font-weight: 600;
    }

    .lines {
        margin: 0;
        padding: 0.45rem 0 0.55rem;
        list-style: none;
    }
</style>
