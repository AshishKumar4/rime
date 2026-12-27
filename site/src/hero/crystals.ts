// Grows the frost once, before the first frame: every needle of ice on the pane,
// with the time at which each end of it freezes. Crystals branch at 60 degrees,
// as ice does, and a tip stops where it meets ice that froze before it, so tips
// advance in time order.
//
// Lengths are CSS pixels, y up from the bottom of the pane. Time runs from 0 to 1
// while the page opens and from 1 to 2 as the reader scrolls the pane away.

import { random } from './gl';
import type { Quiet } from './placement';

/** Floats per needle: both ends, half width and freezing time at each end, then facet and word. */
export const NEEDLE_FLOATS = 10;

export interface Word {
	/** One byte per CSS pixel, rows from the bottom: whether the glyphs cover it. */
	mask: Uint8Array;
	/** The ink's box: left, bottom, right, top. */
	box: [number, number, number, number];
}

/** One order of branch: how far apart its side branches sit, how long and how fast they grow, how thick they are. */
interface Order {
	halfWidth: number;
	gap: number;
	sideLength: number;
	sideSpeed: number;
}

interface Tip {
	x: number;
	y: number;
	/** Where the needle being drawn began, and when. */
	fromX: number;
	fromY: number;
	fromTime: number;
	fromWidth: number;
	time: number;
	direction: number;
	bend: number;
	length: number;
	left: number;
	speed: number;
	sinceBranch: number;
	orders: Order[];
	id: number;
	parent: number;
	facet: number;
	/** 1 for the word's crystals, which may leave the glyphs only by a short fringe. */
	word: 0 | 1;
	outside: boolean;
	/** How far the word's glyphs keep this tip away. */
	berth: number;
}

const STEP = 1.5; // pixels a tip advances between looks at the ice ahead
const CELL = 2; // pixels per cell of the grid that remembers the ice
const TICKS = 256; // time steps per unit of time
const SIXTH = Math.PI / 3;
// Rime grows into the wind that carries the fog, so the word's spikes are longest on this side.
export const WIND: [number, number] = [0.86, -0.5];

const FERN: Order[] = [
	{ halfWidth: 1.7, gap: 7.5, sideLength: 64, sideSpeed: 190 },
	{ halfWidth: 1.1, gap: 6.2, sideLength: 18, sideSpeed: 105 },
	{ halfWidth: 0.85, gap: 0, sideLength: 0, sideSpeed: 0 },
];
const GRAIN: Order[] = [
	{ halfWidth: 1.5, gap: 3.6, sideLength: 8, sideSpeed: 60 },
	{ halfWidth: 1, gap: 0, sideLength: 0, sideSpeed: 0 },
];
const SPIKE: Order[] = [
	{ halfWidth: 1.35, gap: 4.2, sideLength: 6, sideSpeed: 42 },
	{ halfWidth: 0.75, gap: 0, sideLength: 0, sideSpeed: 0 },
];
const PLATE: Order[] = [
	{ halfWidth: 1.6, gap: 7, sideLength: 26, sideSpeed: 80 },
	{ halfWidth: 1, gap: 0, sideLength: 0, sideSpeed: 0 },
];

export function growFrost(w: number, h: number, word: Word, quiet: Quiet, seed: number): Float32Array {
	const rand = random(seed);
	const columns = Math.ceil(w / CELL);
	const rows = Math.ceil(h / CELL);
	const ice = new Int32Array(columns * rows);
	const needles: number[] = [];
	const queue: Tip[][] = Array.from({ length: 2 * TICKS + 1 }, () => []);
	let ids = 0;

	const inWord = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && word.mask[Math.floor(y) * w + Math.floor(x)] === 1;
	const nearWord = (x: number, y: number, by: number) =>
		x > word.box[0] - by && x < word.box[2] + by && y > word.box[1] - by && y < word.box[3] + by;
	/** Whether a glyph is within `by` of a point. */
	const crowds = (x: number, y: number, by: number) => {
		if (!nearWord(x, y, by)) return false;
		for (let k = 0; k < 8; k++) if (inWord(x + by * Math.cos((k * Math.PI) / 4), y + by * Math.sin((k * Math.PI) / 4))) return true;
		return inWord(x, y);
	};
	const isQuiet = (x: number, y: number) => x < quiet.right && y < h - quiet.top;

	/** Lay down the needle the tip has drawn since `from`, and start the next one here. */
	const deposit = (tip: Tip) => {
		const width = tip.orders[0].halfWidth * (0.28 + 0.72 * Math.sqrt(Math.max(0, tip.left / tip.length)));
		needles.push(tip.fromX, tip.fromY, tip.x, tip.y, tip.fromWidth, width, tip.fromTime, tip.time, tip.facet, tip.word);
		tip.fromX = tip.x;
		tip.fromY = tip.y;
		tip.fromTime = tip.time;
		tip.fromWidth = width;
	};
	const schedule = (tip: Tip) => {
		const tick = Math.floor(tip.time * TICKS);
		if (tick < queue.length) queue[tick].push(tip);
		else deposit(tip);
	};
	const seedTip = (x: number, y: number, direction: number, time: number, length: number, speed: number, orders: Order[], more: Partial<Tip> = {}) => {
		const tip: Tip = {
			x, y, direction, time, length, speed, orders,
			fromX: x, fromY: y, fromTime: time, fromWidth: orders[0].halfWidth,
			bend: 0, left: length, sinceBranch: orders[0].gap * 0.5, id: ++ids, parent: 0, facet: rand(), word: 0, outside: false, berth: 15 + 30 * rand(),
			...more,
		};
		schedule(tip);
	};
	const star = (x: number, y: number, time: number, length: number, speed: number, orders: Order[], word: 0 | 1) => {
		const axis = rand() * SIXTH;
		const id = ++ids;
		for (let arm = 0; arm < 6; arm++) seedTip(x, y, axis + arm * SIXTH, time, length, speed, orders, { parent: id, word });
	};

	// The word: grains of ice nucleate all through the glyphs, left to right, and fill them.
	const [left, bottom, right, top] = word.box;
	const spacing = Math.max(6, Math.min(12, (right - left) / 60));
	const arrival = (x: number) => 0.04 + (0.3 * (x - left)) / Math.max(1, right - left);
	for (let y = bottom; y < top; y += spacing) {
		for (let x = left; x < right; x += spacing) {
			const px = x + rand() * spacing;
			const py = y + rand() * spacing;
			if (inWord(px, py)) star(px, py, arrival(px) + rand() * 0.1, 7 + rand() * 13, 75, GRAIN, 1);
		}
	}
	// Then spikes of rime stand off its edges, longest into the wind.
	for (let y = Math.floor(bottom); y < top; y++) {
		for (let x = Math.floor(left); x < right; x++) {
			if (!inWord(x, y) || rand() > 0.34) continue;
			let nx = 0;
			let ny = 0;
			for (let dy = -3; dy <= 3; dy++) {
				for (let dx = -3; dx <= 3; dx++) {
					if (!inWord(x + dx, y + dy)) {
						nx += dx;
						ny += dy;
					}
				}
			}
			const edge = !inWord(x - 1, y) || !inWord(x + 1, y) || !inWord(x, y - 1) || !inWord(x, y + 1);
			const norm = Math.hypot(nx, ny);
			if (!edge || norm === 0) continue;
			const windward = Math.max(0, -(nx * WIND[0] + ny * WIND[1]) / norm);
			const length = (4 + 20 * rand() ** 3) * (0.55 + 1.15 * windward) * (spacing / 11);
			seedTip(x, y, Math.atan2(ny, nx) + (rand() - 0.5) * 0.9, arrival(x) + 0.2 + rand() * 0.22, length, 62, SPIKE, { word: 1, outside: true });
		}
	}

	// Ferns creep in from the edges of the pane, short where the copy sits.
	const perimeter = 2 * (w + h);
	for (let along = rand() * 60; along < perimeter; along += 45 + rand() * 85) {
		const [x, y, inward] =
			along < w ? [along, 0, Math.PI / 2]
			: along < w + h ? [w - 1, along - w, Math.PI]
			: along < 2 * w + h ? [along - w - h, h - 1, -Math.PI / 2]
			: [0, along - 2 * w - h, 0];
		const reach = Math.min(w, h) * (0.14 + 0.36 * rand() ** 1.6);
		const length = isQuiet(x, y) ? 24 + rand() * 40 : reach;
		seedTip(x, y, inward + (rand() - 0.5) * 1.5, 0.04 + rand() * 0.22, length, 400, FERN, { bend: (rand() - 0.5) * 0.008 });
	}
	// A few whole snow crystals grow in the open.
	for (let k = 0; k < (w * h) / 62_000; k++) {
		const x = rand() * w;
		const y = rand() * h;
		if (nearWord(x, y, 46) || (isQuiet(x, y) && rand() < 0.8)) continue;
		const length = 11 + 26 * rand() ** 2;
		star(x, y, 0.22 + rand() * 0.35, length, length / 0.36, PLATE.map((order) => ({ ...order, gap: length / 4.4, sideLength: length * 0.5, sideSpeed: length / 0.75 })), 0);
	}
	// Past time 1 ice closes over what is still clear.
	for (let y = 0; y < h; y += 64) {
		for (let x = 0; x < w; x += 64) star(x + rand() * 64, y + rand() * 64, 1.02 + rand() * 0.45, 70, 130, PLATE, 0);
	}

	for (const tips of queue) {
		// A tip that advances within this tick joins the end of the list being walked.
		for (const tip of tips) {
			const x = tip.x + Math.cos(tip.direction) * STEP;
			const y = tip.y + Math.sin(tip.direction) * STEP;
			const cell = Math.floor(y / CELL) * columns + Math.floor(x / CELL);
			const here = Math.floor(tip.y / CELL) * columns + Math.floor(tip.x / CELL);
			const gone = x < 0 || y < 0 || x >= w || y >= h;
			const met = gone || cell === here ? 0 : ice[cell];
			const rooted = tip.length - tip.left < 2.5 * CELL;
			const blocked = met !== 0 && met !== tip.id && !(rooted && met === tip.parent);
			if (gone || blocked || tip.left <= 0 || (!tip.word && tip.time < 1 && crowds(x, y, tip.berth))) {
				deposit(tip);
				continue;
			}
			ice[cell] = rooted && tip.parent ? tip.parent : tip.id;
			tip.x = x;
			tip.y = y;
			tip.left -= STEP;
			tip.time += STEP / tip.speed;
			tip.direction += tip.bend * STEP;
			if (tip.word && !tip.outside && !inWord(x, y)) {
				tip.outside = true;
				tip.left = Math.min(tip.left, 1 + rand() * 4);
			}
			if (tip.time < 1 && tip.orders === FERN && isQuiet(x, y)) tip.left = Math.min(tip.left, 30);
			const [order, side] = tip.orders;
			tip.sinceBranch += STEP;
			if (side && tip.sinceBranch >= order.gap) {
				tip.sinceBranch = 0;
				const length = Math.min(order.sideLength, 6 + tip.left * 0.8) * (0.72 + 0.28 * rand());
				for (const turn of [-SIXTH, SIXTH]) {
					seedTip(x, y, tip.direction + turn, tip.time, length, order.sideSpeed, tip.orders.slice(1), {
						parent: tip.id, word: tip.word, outside: tip.outside, berth: tip.berth, facet: (tip.facet + 0.13 + 0.1 * rand()) % 1,
					});
				}
			}
			// A bending stem is laid down as short straight needles.
			if (tip.bend !== 0 && Math.hypot(x - tip.fromX, y - tip.fromY) > 9) deposit(tip);
			schedule(tip);
		}
	}
	return new Float32Array(needles);
}
