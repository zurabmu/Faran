<script lang="ts">
    import type { HTMLAnchorAttributes } from "svelte/elements";
    import Content from "@/shared/actions/Content.svelte";

    // svelte-ignore custom_element_props_identifier
    // The rest of the props carry attachments and link attributes onto the link.
    let { label, icon, ...attributes }: { label: string; icon: string } & Omit<HTMLAnchorAttributes, "title" | "children"> = $props();
</script>

<a title={label} {...attributes}><Content {label} {icon} /></a>
