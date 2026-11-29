/**
 * Calls `onResize` whenever an element changes its size on screen, until the returned function is
 * called.
 */
export type SizeWatcher = (onResize: () => void) => () => void;

/**
 * Creates size watchers.
 */
export const sizeWatcher = {
    /**
     * Watches the size of `element` on screen.
     */
    of(element: Element): SizeWatcher {
        return (onResize) => {
            const resizes = new ResizeObserver(onResize);
            resizes.observe(element);
            return () => resizes.disconnect();
        };
    },
};
