import { tick } from "svelte";
import { listen, stopAll } from "@/shared/dom/events";

/**
 * The element that the address links to, when the page has one.
 */
export function linkedElement(): HTMLElement | undefined {
    return document.getElementById(decodeURIComponent(window.location.hash.slice(1))) ?? undefined;
}

/**
 * Returns the slot of the child of `host` that holds the element the address links to, or an
 * empty string when no child of `host` holds the linked element.
 */
export function linkedSlotIn(host: HTMLElement): string {
    const holder = linkedElement()?.closest<HTMLElement>("[slot]");
    const isChildOfHost = holder?.parentElement === host;
    return isChildOfHost ? holder.slot : "";
}

/**
 * Calls `show` with the slot of the child of `host` that holds the element the address links
 * to, now and whenever the address changes, and scrolls to that element once `show` made it
 * visible. `show` returns whether it showed the slot. Returns a function that stops listening.
 */
export function showLinkedSlots(host: HTMLElement, show: (slot: string) => boolean): () => void {
    const showLinked = async (): Promise<void> => {
        const slot = linkedSlotIn(host);
        if (slot === "" || !show(slot)) return;
        await tick();
        linkedElement()?.scrollIntoView();
    };
    void showLinked();
    const listener = () => void showLinked();
    window.addEventListener("hashchange", listener);
    return () => window.removeEventListener("hashchange", listener);
}

/**
 * Calls `show` with the ID that the address links to, now, whenever the address changes, and
 * whenever a link to the current address is clicked again. Returns a function that stops
 * listening.
 */
export function followLinkedIds(show: (id: string) => void): () => void {
    const showLinked = (): void => {
        const linked = linkedElement();
        if (linked !== undefined) show(linked.id);
    };
    showLinked();
    return stopAll([
        listen(window, "hashchange", showLinked, {}),
        listen(
            document,
            "click",
            (event) => {
                if (linksToAddress(event)) showLinked();
            },
            {},
        ),
    ]);
}

function linksToAddress(event: MouseEvent): boolean {
    const link = event.composedPath().find((target) => target instanceof HTMLAnchorElement);
    return link instanceof HTMLAnchorElement && link.hash !== "" && link.hash === window.location.hash;
}
