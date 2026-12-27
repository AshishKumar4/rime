// Two ways to compute a softmax's maximum and the sum it divides by, value by
// value: as written, and as one walk that rescales its sum when the maximum grows
// (the "online walk decoupling" rules, rust/crates/rime-algebra/src/derive_rules.rs).

/** What a walk holds after one read. */
export interface Read {
	at: number;
	max: number;
	/** The sum, once the walk has begun it. */
	sum: number | null;
	/** What this read multiplied the sum by, where the maximum grew. */
	rescaled: number | null;
}

export function asWritten(x: number[]): Read[] {
	let max = -Infinity;
	const first = x.map((value, at) => ({ at, max: (max = Math.max(max, value)), sum: null, rescaled: null }));
	let sum = 0;
	return [...first, ...x.map((value, at) => ({ at, max, sum: (sum += Math.exp(value - max)), rescaled: null }))];
}

export function oneWalk(x: number[]): Read[] {
	let max = -Infinity;
	let sum = 0;
	return x.map((value, at) => {
		const next = Math.max(max, value);
		const factor = Math.exp(max - next);
		sum = sum * factor + Math.exp(value - next);
		const grew = at > 0 && next > max;
		max = next;
		return { at, max, sum, rescaled: grew ? factor : null };
	});
}

export const WALKS = { written: asWritten, walked: oneWalk };
export type Walk = keyof typeof WALKS;

/** The text a walk's readouts show after `reads` of its reads. */
export function readouts(steps: Read[], reads: number): { max: string; sum: string; reads: string } {
	const step = steps[reads - 1];
	return { max: step ? step.max.toFixed(3) : '-', sum: step?.sum != null ? step.sum.toFixed(3) : '-', reads: String(reads) };
}
