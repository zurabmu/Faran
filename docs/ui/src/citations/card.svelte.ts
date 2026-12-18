import type { Attachment } from "svelte/attachments";
import { copiesOf } from "@/shared/dom/copies";
import { listen, stopAll } from "@/shared/dom/events";
import { HoverCard } from "@/shared/hover-card.svelte";
import { referenceOf } from "@/citations/reference";

const GAP = 8;
const POSITIONING = { placement: "top-start", strategy: "fixed", gutter: GAP, overflowPadding: GAP } as const;

/**
 * The card that shows the reference of a citation while the pointer or the focus is on the citation.
 * Create the card while the `<script>` block of a Svelte component runs, not later in an event
 * handler or a callback.
 */
export class CitationCard {
    readonly hoverCard: HoverCard;
    readonly #host: HTMLElement;

    constructor({ id, host }: { id: string; host: HTMLElement }) {
        this.hoverCard = new HoverCard(() => ({ id, positioning: POSITIONING }));
        this.#host = host;
    }

    /**
     * Fills the card with copies of the reference.
     */
    readonly showReference: Attachment<HTMLElement> = (card) => copiesOf([...referenceOf(this.#host).childNodes])(card);

    /**
     * Opens the card while the focus is inside the citation.
     */
    readonly openOnFocus: Attachment<HTMLElement> = (citation) => {
        // Svelte's event handlers miss focus events from the slotted link, so the citation listens natively.
        return stopAll([listen(citation, "focusin", () => this.hoverCard.api.setOpen(true), {}), listen(citation, "focusout", () => this.hoverCard.api.setOpen(false), {})]);
    };
}
