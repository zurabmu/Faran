const SIGNIFICANT_DIGITS = 3;

/**
 * Formats values as the player shows them.
 */
export const format = {
    /**
     * Returns a value as the player shows it, rounded to three significant digits.
     */
    value(value: number): string {
        return Number(value.toPrecision(SIGNIFICANT_DIGITS)).toString();
    },
};
