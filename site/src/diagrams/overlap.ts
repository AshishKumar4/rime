// A Blackwell GEMM loop two ways, in one window of time: three shared-memory stages and two
// halves of tensor memory kept busy, or one of each waited on in turn.

type Bar = { from: number; to: number; kind: 'load' | 'product' | 'hold' | 'read' | 'store' };
export type Lane = { name: string; bars: Bar[] };
export const WINDOW = 25;
const LOAD = 3.4;
const PRODUCT = 2;
const STEPS = 3; // products to a tile
const READ = 1;
const STORE = 2.4;

/** A loop whose step k loads at `start(k)` into one of `stages`, holds tiles in `halves`, and stores before or after its release. */
function loop(start: (step: number) => number, stages: number, halves: number, releaseFirst: boolean): Lane[] {
	const lanes: Lane[] = [0, 1, 2].map((stage) => ({ name: `stage ${stage}`, bars: [] }));
	const tiles: Lane[] = ['A', 'B'].map((half) => ({ name: `TMEM ${half}`, bars: [] }));
	const stores: Lane = { name: 'stores', bars: [] };
	for (let step = 0; start(step) < WINDOW; step++) {
		const loaded = start(step) + LOAD;
		lanes[step % stages].bars.push({ from: start(step), to: loaded, kind: 'load' }, { from: loaded, to: loaded + PRODUCT, kind: 'product' });
	}
	for (let tile = 0; start(tile * STEPS) + LOAD < WINDOW; tile++) {
		const first = start(tile * STEPS) + LOAD;
		const last = start(tile * STEPS + STEPS - 1) + LOAD + PRODUCT;
		const half = tiles[tile % halves].bars;
		half.push({ from: first, to: last, kind: 'hold' }, { from: last, to: last + READ + (releaseFirst ? 0 : STORE), kind: 'read' });
		stores.bars.push({ from: last + READ, to: last + READ + STORE, kind: 'store' });
	}
	return [...lanes, ...tiles, stores].map(({ name, bars }) => ({ name, bars: bars.filter(({ from }) => from < WINDOW).map((bar) => ({ ...bar, to: Math.min(bar.to, WINDOW) })) }));
}

export const RING = loop((step) => PRODUCT * step, 3, 2, true);
export const SERIAL = loop((step) => (LOAD + PRODUCT) * step + (READ + STORE) * Math.floor(step / STEPS), 1, 1, false);

/** The five overlap rules, and whether the loop that waits on each step breaks them. */
export const RULES = [
	{ name: 'needed-waits', asks: 'a load waits only for what frees its buffer', broken: true },
	{ name: 'loads-in-flight', asks: 'a loop keeps two loads in flight', broken: true },
	{ name: 'live-buffers', asks: 'every stage and half holds values at once', broken: true },
	{ name: 'release-before-store', asks: 'tensor memory is freed before the stores', broken: true },
	{ name: 'coalesced-stores', asks: '16 aligned bytes go in one store', broken: false },
];
