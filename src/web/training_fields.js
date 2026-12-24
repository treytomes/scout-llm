// Parse the entire field. parseFloat/parseInt silently accept invalid suffixes.
export function parseRate(text, floor) {
    const literal = text.trim();
    const rate = Number(literal);
    if (!Number.isFinite(floor) || floor <= 0) {
        throw new Error("Learning rate minimum unavailable. Reload the training page.");
    }
    if (!/^\+?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(literal) ||
        !Number.isFinite(rate) || rate < floor) {
        throw new Error(`Learning rate must be a finite decimal or scientific number ≥ ${floor}.`);
    }
    return rate;
}

export function parseCount(text, label) {
    const literal = text.trim();
    const count = Number(literal);
    if (!/^\d+$/.test(literal) || !Number.isSafeInteger(count) || count < 1) {
        throw new Error(`${label} must be a whole number from 1 to ${Number.MAX_SAFE_INTEGER} (digits only).`);
    }
    return count;
}
