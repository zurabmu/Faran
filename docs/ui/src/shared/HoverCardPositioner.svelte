<script lang="ts">
    import type { Snippet } from "svelte";
    import type { HoverCard } from "@/shared/hover-card.svelte";

    let { card, children }: { card: HoverCard; children: Snippet } = $props();
</script>

<span class="positioner" popover="manual" {...card.api.getPositionerProps()} {@attach card.showWhileOpen}>{@render children()}</span>

<style>
    .positioner {
        inset: auto;
        margin: 0;
        padding: 0;
        border: none;
        background: none;
        overflow: visible;
    }
</style>
