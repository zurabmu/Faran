<script lang="ts">
    import { backendChoice } from "@/backends/choice.svelte";
    import type { Tabs } from "@/shared/tabs.svelte";

    let { tabs }: { tabs: Tabs } = $props();
</script>

<div class="tabs" {...tabs.api.getListProps()}>
    {#each backendChoice.backends as backend (backend)}
        <button type="button" {...tabs.triggerProps(backend)}>{backend}</button>
    {/each}
</div>

<style>
    .tabs {
        display: flex;
    }

    button {
        margin-bottom: -1px;
        padding: 0.35rem 0.9rem;
        border: 1px solid transparent;
        border-bottom: none;
        background: none;
        color: var(--faran-text-muted, #c9c0d4);
        cursor: pointer;
        font: inherit;
        font-size: 0.72rem;
        font-weight: 600;
    }

    button:is(:hover, :focus-visible) {
        color: var(--faran-text, #f1ecf4);
    }

    button[aria-selected="true"] {
        position: relative;
        border-color: var(--faran-rule, #2b2636);
        background-color: var(--faran-surface, #17141f);
        color: var(--faran-text, #f1ecf4);
        box-shadow: inset 0 2px 0 var(--faran-start-text, #ffa487);
    }
</style>
