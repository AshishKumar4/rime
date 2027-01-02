// What the cards show, worked out once for the shaders (scenes.ts) and the flat
// drawings (sketch.ts): graphs, a real register allocation, a cost frontier. Positions
// are in a scene's units, from the card's middle with y up.

import { random } from '../hero/gl';

/** A tensor graph of four layers, its nodes ordered two ways: x, y in one order, y in the other, layer. */
export const TENSORS = [
	[-178, 48, -16, 0], [-178, 16, 48, 0], [-178, -16, -48, 0], [-178, -48, 16, 0],
	[-130, 34, 0, 1], [-130, 0, -34, 1], [-130, -34, 34, 1],
	[-82, 21, -21, 2], [-82, -21, 21, 2],
	[-34, 0, 0, 3],
];
export const TENSOR_EDGES = [[0, 4], [1, 4], [1, 5], [2, 5], [2, 6], [3, 6], [4, 7], [5, 7], [5, 8], [6, 8], [7, 9], [8, 9]];
/** The BLAKE3 digest the graph hashes to: columns of ice, a byte each. */
export const DIGEST = { first: 4, pitch: 5.9, bytes: 32 };

/** The rows of a 128-byte tile, 16 bytes to a cell, over the shared-memory banks that serve them. */
export const TILE = { rows: 8, cell: 43, row: 11, top: 59 };
/** The cell a row's `atom` lands in under the B128 swizzle: address bits 7 to 9 over bits 4 to 6 (rime-cute's Swizzle<3, 4, 3>). */
export const swizzled = (atom: number, row: number): number => atom ^ row;

/** The cheapest time for each amount of memory, both from 0 to 1, and the plot they are drawn in. */
export const FRONTIER = { floor: 0.07, bend: 0.085, start: 0.1 };
export const frontier = (u: number): number => FRONTIER.floor + FRONTIER.bend / (u + FRONTIER.start);
export const PLOT = { left: -164, width: 328, bottom: -56, height: 112 };
const plot = (u: number, v: number) => [PLOT.left + PLOT.width * u, PLOT.bottom + PLOT.height * v];
export const KEPT = 11; // programs on the frontier
export const BEST = 3; // the one the solver picks
/** Where each program sits in the cloud of equal ones, and where its cost puts it. The first KEPT are on the frontier. */
export const PROGRAMS = (() => {
	const rand = random(5);
	const middles = [[-96, 14], [-34, -16], [22, 24], [78, -12], [128, 20]];
	return Array.from({ length: 40 }, (_, i) => {
		const [x, y] = middles[i % middles.length];
		const turn = 2 * Math.PI * rand();
		const reach = 29 * Math.sqrt(rand());
		const u = i < KEPT ? (i + 0.4) / KEPT : 0.1 + 0.88 * rand();
		const over = i < KEPT ? 0 : 0.1 + 0.42 * rand();
		return [x + 1.25 * reach * Math.cos(turn), y + reach * Math.sin(turn), ...plot(u, Math.min(0.97, frontier(u) + over))];
	});
})();
export const ROUND = 15; // seconds from cloud to frontier and back
const ease = (x: number) => Math.min(1, Math.max(0, x)) ** 2 * (3 - 2 * Math.min(1, Math.max(0, x)));
/** Where every program is at a moment, and how far it has settled, from 0 in the cloud to 1 at its cost. */
export function settle(seconds: number): number[] {
	const moment = seconds % ROUND;
	return PROGRAMS.flatMap(([x, y, a, b], i) => {
		const late = 1.3 * ((i * 0.618) % 1);
		const there = ease((moment - 2.6 - late) / 1.5) - ease((moment - 13 - 0.6 * late) / 1.4);
		const drift = [3.2 * Math.sin(seconds * 0.8 + i * 1.7), 3.2 * Math.cos(seconds * 0.7 + i * 2.3)];
		return [(x + drift[0]) * (1 - there) + a * there, (y + drift[1]) * (1 - there) + b * there, there];
	});
}
/** Each program's rewrites: the two nearest ones after it. */
export const REWRITES = PROGRAMS.flatMap(([x, y], i) =>
	PROGRAMS.map(([a, b], j) => ({ j, far: Math.hypot(a - x, b - y) }))
		.filter(({ j }) => j > i)
		.sort((p, q) => p.far - q.far)
		.slice(0, 2)
		.map(({ j }) => [i, j]));

/** Live ranges over one period of a kernel: start, length, the row of its virtual register, and the physical register a linear scan gives it. */
export const PERIOD = 540;
export const VIRTUAL = 34;
export const RANGES = (() => {
	const rand = random(23);
	const rows = Array.from({ length: VIRTUAL }, (_, row) => ({ row, key: rand() })).sort((a, b) => a.key - b.key);
	const registers: { first: number; end: number }[] = [];
	return rows.map(({ row }, i) => {
		const start = ((i + rand()) / VIRTUAL) * PERIOD;
		const end = start + 40 + 100 * rand() ** 1.4;
		// The kernel loops, so a range must also end before its register's first one comes round again.
		let physical = registers.findIndex((register) => register.end + 8 <= start && end + 8 <= register.first + PERIOD);
		if (physical < 0) physical = registers.push({ first: start, end }) - 1;
		registers[physical].end = end;
		return [start, end - start, row, physical];
	});
})();
export const PHYSICAL = 1 + Math.max(...RANGES.map(([, , , physical]) => physical));
/** How far apart the registers lie before the pass and after it. */
export const SPREAD = { virtual: 120 / (VIRTUAL - 1), physical: Math.min(15, 104 / PHYSICAL) };

/** The pieces a fused kernel is made of: the middle of each in the slab, and where it comes from around it. */
export const SLAB = [52, 25];
export const SHARDS = [
	[-37, 13, -30, 26], [-32, -14, -40, -20], [-9, 3, -8, 34], [3, -18, 6, -34],
	[14, 15, 20, 30], [33, -9, 26, -26], [43, 14, 40, 14],
];

/** The kernels of a step: x, y, half their width, and whether their launch edge in is programmatic. */
export const HEADER = { x: -160, y: 2, width: 23, height: 47 };
export const KERNELS = [
	[-88, 2, 17], [-28, 42, 20], [-28, 2, 15], [-28, -38, 21],
	[38, 24, 19], [38, -20, 17], [102, 2, 21], [162, 30, 15], [162, -26, 17],
];
/** Which kernel waits on which; a third entry of 1 launches the second while the first still runs. */
export const WAITS = [[0, 1, 0], [0, 2, 1], [0, 3, 0], [1, 4, 1], [2, 4, 0], [2, 5, 0], [3, 5, 1], [4, 6, 0], [5, 6, 1], [6, 7, 1], [6, 8, 0]];
