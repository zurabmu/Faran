import * as hoverCard from "@zag-js/hover-card";
import { normalizeProps, useMachine } from "@zag-js/svelte";
import type { Attachment } from "svelte/attachments";
import { RootNode } from "@/shared/dom/root";

const CLOSE_DELAY = 160;

/**
 * A card that opens at once while the pointer or the focus is on a trigger of the card, and closes
 * shortly after the pointer leaves the trigger and the card. The props of the hover card machine
 * that the constructor gets override the delays. Create the card while the `<script>` block of a
 * Svelte component runs, not later in an event handler or a callback.
 */
export class HoverCard {
    readonly root = new RootNode();
    readonly api: hoverCard.Api;

    constructor(props: () => Partial<hoverCard.Props>) {
        const service = useMachine(hoverCard.machine, () => ({
            getRootNode: this.root.get,
            openDelay: 0,
            closeDelay: CLOSE_DELAY,
            ...props(),
        }));
        this.api = $derived(hoverCard.connect(service, normalizeProps));
    }

    /**
     * Shows the positioner as a popover while the card is open.
     */
    readonly showWhileOpen: Attachment<HTMLElement> = (positioner) => {
        $effect(() => {
            if (this.api.open) positioner.showPopover();
            else if (positioner.matches(":popover-open")) positioner.hidePopover();
        });
    };
}

/**
 * Returns the `ids.trigger` prop of a hover card whose triggers are elements with IDs from the
 * props of another machine, such as the rows of a tree view. `idOf` returns the ID of the trigger
 * with the trigger value `value`.
 */
export function sharedTriggerIds(idOf: (value: string) => string): (value?: string) => string {
    // The machine also asks for the ID of a trigger without a value, which no element has.
    return (value) => (value === undefined ? "" : idOf(value));
}
