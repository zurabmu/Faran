<svelte:options customElement={{ tag: "faran-backends" }} />

<script lang="ts">
    import BackendTabs from "@/backends/BackendTabs.svelte";
    import { backendChoice, backendTabs } from "@/backends/choice.svelte";
    import { showLinkedSlots } from "@/shared/dom/linked";

    const element = $host();
    const id = $props.id();
    const tabs = backendTabs(id);

    $effect(() => showLinkedSlots(element, (slot) => backendChoice.chooseSlot(slot)));
</script>

<div {...tabs.api.getRootProps()} {@attach tabs.root.attach}>
    <div class="list">
        <BackendTabs {tabs} />
    </div>
    <div {...tabs.contentProps(backendChoice.backend)}>
        <svelte:element this={"slot"} name={backendChoice.backend} />
    </div>
</div>

<style>
    :host {
        display: block;
        margin: 2rem 0;
    }

    @media screen and (max-width: 44.984375em) {
        :host {
            margin-inline: calc(50% - 50vw);
        }

        .list {
            padding-inline: 0.8rem;
        }
    }
</style>
