<script lang="ts">
    import Icon from "@/shared/Icon.svelte";

    let { label, icon }: { label: string; icon: string } = $props();
</script>

<span class="action-icon"><Icon path={icon} /></span>
<span class="action-label">{label}</span>
