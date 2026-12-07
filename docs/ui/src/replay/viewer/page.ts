const VISUALIZATION_PARAMETER = "visualization";
const NARROW_PAGE = window.matchMedia("(max-width: 560px)");

/**
 * Returns the path of the `.rrd` file that is given in the address of the page that shows the
 * Rerun viewer, or an empty string when the address contains no such path.
 */
export function requestedVisualization(): string {
    return new URLSearchParams(window.location.search).get(VISUALIZATION_PARAMETER) ?? "";
}

/**
 * Shows a message in `parent` on how to add the path of a `.rrd` file to the address of the page
 * that shows the Rerun viewer.
 */
export function showUsage(parent: HTMLElement): void {
    const message = document.createElement("p");
    message.id = "message";
    message.textContent = `Add ?${VISUALIZATION_PARAMETER}=<path to .rrd file> to the address.`;
    parent.replaceChildren(message);
}

/**
 * Returns the URL of the `.rrd` file at `visualization`, which is a path relative to the address
 * of the page that shows the Rerun viewer.
 */
export function addressOf(visualization: string): URL {
    return new URL(visualization, window.location.href);
}

/**
 * Tells whether the page that shows the Rerun viewer is too narrow to show the views of a replay
 * side by side.
 */
export const pageWidth = {
    isNarrow(): boolean {
        return NARROW_PAGE.matches;
    },

    /**
     * Calls `onChange` whenever the page becomes narrow or stops being narrow.
     */
    onChange(onChange: () => void): void {
        NARROW_PAGE.addEventListener("change", onChange);
    },
};
