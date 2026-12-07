<script lang="ts">
    import type { Snippet } from "svelte";

    let { children }: { children: Snippet } = $props();
</script>

<span class="actions">{@render children()}</span>

<style>
    .actions {
        --button-size: 1.6rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
    }

    .actions :global(:is(a, button)) {
        display: inline-flex;
        align-items: center;
        min-height: var(--button-size);
        padding: 0 0.6rem;
        border: 1px solid var(--faran-rule-strong, #3e3650);
        border-radius: 2px;
        background: none;
        color: var(--faran-text, #f1ecf4);
        font-family: inherit;
        font-size: 0.66rem;
        font-weight: 600;
        text-decoration: none;
        cursor: pointer;
    }

    .actions :global(button:has(> .icon:only-child)) {
        justify-content: center;
        width: var(--button-size);
        padding: 0;
    }

    .actions :global(:is(a, button:enabled):is(:hover, :focus-visible, [aria-pressed="true"])) {
        border-color: var(--faran-end, #7f83f0);
        color: var(--faran-end-text, #a3a6ff);
    }

    .actions :global(button:disabled) {
        cursor: default;
        opacity: 0.5;
    }

    .actions :global(button[aria-pressed="true"]) {
        background-color: var(--faran-end-wash, rgba(127, 131, 240, 0.14));
    }

    .actions :global(.action-icon) {
        display: none;
    }

    @media screen and (max-width: 44.984375em) {
        .actions :global(.action-icon) {
            display: contents;
        }

        .actions :global(.action-label) {
            position: absolute;
            width: 1px;
            height: 1px;
            overflow: hidden;
            clip-path: inset(50%);
            white-space: nowrap;
        }

        .actions :global(:is(a, button):has(> .action-icon)) {
            position: relative;
            justify-content: center;
            width: var(--button-size);
            padding: 0;
        }
    }

    @media (pointer: coarse) {
        .actions {
            --button-size: 2.2rem;
        }

        .actions :global(:is(a, button)) {
            padding: 0 0.9rem;
        }
    }
</style>
