<svelte:options
    customElement={{ tag: "faran-algorithm", props: { number: { type: "String" }, name: { type: "String" }, backendLines: { type: "Boolean", attribute: "backend-lines" } } }}
/>

<script lang="ts">
    import { AlgorithmSymbols } from "@/algorithm/algorithm-symbols.svelte";
    import Lines from "@/algorithm/Lines.svelte";
    import { ShownTree } from "@/algorithm/shown-tree";
    import Symbols from "@/algorithm/Symbols.svelte";
    import BackendTabs from "@/backends/BackendTabs.svelte";
    import { BACKENDS, type Backend, backendChoice, backendTabs } from "@/backends/choice.svelte";
    import { typesetMath } from "@/math/typeset";
    import { siteUrl } from "@/shared/site";

    let { number, name, backendLines }: { number: string; name: string; backendLines: boolean } = $props();

    const id = $props.id();
    const labelId = `${id}:label`;
    const element = $host();
    typesetMath(element);
    const symbols = new AlgorithmSymbols(element);
    const tabs = backendTabs(`${id}:backends`);
    const shown = new ShownTree();
    const katexStyles = siteUrl("assets/katex/katex.min.css").href;

    $effect(() => symbols.highlightShown());
</script>

<svelte:document onpointerdown={(event) => symbols.clearOutside(event)} />

<link rel="stylesheet" href={katexStyles} />
<div class="algorithm" {...tabs.api.getRootProps()} {@attach tabs.root.attach} {@attach shown.followLinks}>
    <div class="head">
        <p class="caption" id={labelId}><span class="number">Algorithm {number}</span> <span class="name">{name}</span></p>
        <Symbols {symbols} />
        {#if backendLines}
            <div class="backends">
                <BackendTabs {tabs} />
            </div>
        {/if}
    </div>
    {#if backendLines}
        <div {...tabs.contentProps(backendChoice.backend)}>
            {#key backendChoice.backend}
                {@render rows(backendChoice.backend)}
            {/key}
        </div>
    {:else}
        {@render rows(BACKENDS[0])}
    {/if}
</div>

{#snippet rows(backend: Backend)}
    <Lines host={element} {backend} {labelId} {symbols} {shown} />
{/snippet}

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

    .backends {
        margin: 0.7rem 0 -0.75rem;
    }
</style>
