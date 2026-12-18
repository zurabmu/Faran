<svelte:options customElement={{ tag: "faran-algorithm", props: { number: { type: "String" }, name: { type: "String" } } }} />

<script lang="ts">
    import { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
    import { AlgorithmTree } from "@/algorithm/algorithm-tree.svelte";
    import { LineNote } from "@/algorithm/line-note.svelte";
    import Note from "@/algorithm/Note.svelte";
    import { steps } from "@/algorithm/steps";
    import Steps from "@/algorithm/Steps.svelte";
    import Symbols from "@/algorithm/Symbols.svelte";
    import { typesetMath } from "@/math/typeset";
    import { siteUrl } from "@/shared/site";

    let { number, name }: { number: string; name: string } = $props();

    const id = $props.id();
    const element = $host();
    typesetMath(element);
    const symbols = new AlgorithmSymbols(element);
    const algorithm = steps.read(element);
    const tree = new AlgorithmTree({ id, algorithm, onFocus: (step) => note.followFocus(step), onSelect: (step) => note.followSelection(step) });
    const note = new LineNote({ id: `${id}-note`, tree });
    const katexStyles = siteUrl("assets/katex/katex.min.css").href;

    $effect(() => symbols.highlightShown());
</script>

<svelte:document
    onpointerdown={(event) => {
        symbols.clearOutside(event);
        note.closeOutside(event);
    }}
    onkeydown={(event) => note.closeOnEscape(event)}
/>

<link rel="stylesheet" href={katexStyles} />
<div class="algorithm" {@attach tree.followLinks}>
    <div class="head">
        <p class="caption" {...tree.api.getLabelProps()}><span class="number">Algorithm {number}</span> <span class="name">{name}</span></p>
        <Symbols {symbols} />
    </div>
    <ol class="lines" {...tree.api.getTreeProps()} style:--stage-levels={steps.stageLevelsIn(algorithm)} {@attach tree.root.attach} {@attach note.hoverCard.root.attach}>
        <Steps parent={algorithm} indexPath={[]} indent={0} stages={0} {tree} {note} {symbols} />
    </ol>
    <Note {note} />
</div>

<style>
    :host {
        display: block;
        margin: 1.6em 0;
    }

    .algorithm {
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
        --number-width: 2.6em;
        --bar-width: 0.55em;

        margin: 0;
        padding: 0.45rem 0 0.55rem;
        outline: none;
        list-style: none;
    }

    @media (pointer: coarse) {
        .lines {
            --number-width: 2.4em;
        }
    }
</style>
