import type { Attachment } from "svelte/attachments";
import type { AlgorithmTree } from "@/algorithm/algorithm-tree.svelte";
import { followLinkedIds } from "@/shared/dom/linked";

/**
 * The tree of the rows that an algorithm shows. The rows, and with them the tree, are created
 * again when the reader chooses another backend.
 */
export class ShownTree {
    #tree: AlgorithmTree | undefined;

    /**
     * Returns an attachment that keeps `tree` as the shown tree while the element of the rows is
     * shown.
     */
    keep(tree: AlgorithmTree): Attachment<HTMLElement> {
        return () => {
            this.#tree = tree;
            return () => {
                if (this.#tree === tree) this.#tree = undefined;
            };
        };
    }

    /**
     * Reveals the line that the address links to in the shown tree, now and whenever the address
     * changes or a link to the line in the address is clicked again.
     */
    readonly followLinks: Attachment<HTMLElement> = () => followLinkedIds((id) => void this.#shown().reveal(id));

    #shown(): AlgorithmTree {
        if (this.#tree === undefined) throw new Error("Expected the rows of the algorithm to be shown when a link to a line is followed, but no rows are shown.");
        return this.#tree;
    }
}
