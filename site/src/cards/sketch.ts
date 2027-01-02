// The cards without WebGL2: each scene drawn flat and still on the card's own canvas,
// from the same graphs, ranges and frontier the shaders use.

import { fitCanvas, random } from '../hero/gl';
import type { Theme } from '../hero/hero';
import type { Stage } from './cards';
import { BEST, DIGEST, HEADER, KEPT, KERNELS, PERIOD, PHYSICAL, PLOT, PROGRAMS, RANGES, SLAB, SPREAD, TENSORS, TENSOR_EDGES, TILE, VIRTUAL, WAITS, frontier, swizzled } from './data';
import { WIDTH } from './look';

const INKS: Record<Theme, { ground: [string, string]; line: string; ice: string; live: string }> = {
	dark: { ground: ['#0b1d2c', '#060d16'], line: '#2b5470', ice: '#5f9dc0', live: '#7dd3fc' },
	light: { ground: ['#dcecf8', '#eef7fd'], line: '#9fbfd6', ice: '#8fc3e6', live: '#0284c7' },
};

/** Draws in a scene's units, y up. */
class Pen {
	constructor(readonly ctx: CanvasRenderingContext2D, readonly ink: (typeof INKS)[Theme]) {}
	shape(points: number[][], color: string, alpha = 1): void {
		this.ctx.globalAlpha = alpha;
		this.ctx.fillStyle = color;
		this.ctx.beginPath();
		points.forEach(([x, y]) => this.ctx.lineTo(x, y));
		this.ctx.fill();
	}
	box(x: number, y: number, width: number, height: number, color: string, alpha = 1): void {
		this.shape([[x - width, y - height], [x + width, y - height], [x + width, y + height], [x - width, y + height]], color, alpha);
	}
	hexagon(x: number, y: number, size: number, color: string, alpha = 1): void {
		this.shape(Array.from({ length: 6 }, (_, i) => [x + size * 1.15 * Math.sin((i * Math.PI) / 3), y + size * 1.15 * Math.cos((i * Math.PI) / 3)]), color, alpha);
	}
	prism(x: number, y: number, width: number, reach: number, color: string, alpha = 1): void {
		const shoulder = reach - 1.7 * width;
		this.shape([[x, y + reach], [x + width, y + shoulder], [x + width, y - shoulder], [x, y - reach], [x - width, y - shoulder], [x - width, y + shoulder]], color, alpha);
	}
	/** A line through `points`, or the level-ended curve between two of them. */
	line(points: number[][], color: string, width = 1, alpha = 1): void {
		const { ctx } = this;
		ctx.globalAlpha = alpha;
		ctx.strokeStyle = color;
		ctx.lineWidth = width;
		ctx.beginPath();
		points.forEach(([x, y]) => ctx.lineTo(x, y));
		ctx.stroke();
	}
	wire([ax, ay]: number[], [bx, by]: number[], color = this.ink.line, width = 1): void {
		this.line(Array.from({ length: 17 }, (_, i) => i / 16).map((s) => [ax + (bx - ax) * s, ay + (by - ay) * s * s * (3 - 2 * s)]), color, width);
	}
}

const SKETCHES: Record<string, (pen: Pen) => void> = {
	canon(pen) {
		for (const [from, to] of TENSOR_EDGES) pen.wire(TENSORS[from], TENSORS[to]);
		pen.wire(TENSORS[TENSORS.length - 1], [DIGEST.first + DIGEST.pitch * DIGEST.bytes, 0]);
		for (const [x, y] of TENSORS) pen.hexagon(x, y, 7.6, pen.ink.ice);
		const rand = random(7);
		for (let k = 0; k < DIGEST.bytes; k++) {
			pen.prism(DIGEST.first + k * DIGEST.pitch, 0, 2.5, (15 + 46 * rand()) * Math.sqrt(Math.sin((Math.PI * (k + 1.2)) / (DIGEST.bytes + 1.4))), pen.ink.live, 0.9);
		}
	},
	swizzle(pen) {
		const x = (cell: number) => (cell - 3.5) * TILE.cell;
		for (let row = 0; row < TILE.rows; row++) {
			const y = TILE.top - (row + 0.5) * TILE.row;
			for (let atom = 0; atom < 8; atom++) pen.box(x(swizzled(atom, row)), y, TILE.cell / 2 - 1.6, 4.1, atom === 4 ? pen.ink.live : pen.ink.ice, atom === 4 ? 1 : 0.35);
			const bank = x(swizzled(4, row));
			pen.line([[bank, y], [bank, TILE.top - TILE.rows * TILE.row - 26]], pen.ink.live, 1.5, 0.4);
			for (let i = 0; i < 4; i++) pen.box(bank + ((i - 1.5) * TILE.cell) / 4, TILE.top - TILE.rows * TILE.row - 29, 4.2, 2.4, pen.ink.live);
		}
	},
	extract(pen) {
		const { left, width, bottom, height } = PLOT;
		pen.line([[left - 6, bottom + height], [left - 6, bottom - 6], [left + width, bottom - 6]], pen.ink.line);
		const curve = Array.from({ length: 61 }, (_, i) => i / 60).map((u) => [left + width * u, bottom + height * frontier(u)]);
		pen.line(curve, pen.ink.live, 2);
		PROGRAMS.forEach(([, , x, y], i) => pen.hexagon(x, y, i < KEPT ? 3.8 : 2.4, i < KEPT ? pen.ink.live : pen.ink.ice, i < KEPT ? 1 : 0.6));
		pen.prism(PROGRAMS[BEST][2], PROGRAMS[BEST][3], 5, 10, pen.ink.live);
	},
	allocate(pen) {
		for (const [start, length, virtual, physical] of RANGES) {
			const from = start - PERIOD / 2;
			const end = from + length;
			if (from < -24) pen.line([from, Math.min(-24, end)].map((x) => [x, ((VIRTUAL - 1) / 2 - virtual) * SPREAD.virtual]), pen.ink.ice, 2.2);
			if (end > 24) pen.line([Math.max(24, from), end].map((x) => [x, ((PHYSICAL - 1) / 2 - physical) * SPREAD.physical]), pen.ink.live, SPREAD.physical * 0.75);
		}
		pen.box(0, 0, 1.2, 64, pen.ink.live);
	},
	fuse(pen) {
		const rand = random(3);
		for (let i = 0; i < 16; i++) {
			const [x, y, turn] = [-186 + 150 * (i / 16) + 14 * rand(), 90 * (rand() - 0.5) * (1 - i / 20), rand()];
			pen.shape([0, 1, 2, 3].map((k) => [x + 11 * Math.cos(turn + k * 1.5708), y + 11 * Math.sin(turn + k * 1.5708)]), pen.ink.ice, 0.7);
		}
		pen.line([[40, 0], [WIDTH, 0]], pen.ink.line);
		for (const x of [34, 156]) pen.box(x, 0, SLAB[0], SLAB[1], pen.ink.live, 0.9);
	},
	launch(pen) {
		pen.wire([HEADER.x + HEADER.width, HEADER.y], KERNELS[0]);
		for (const [from, to, early] of WAITS) pen.wire(KERNELS[from], KERNELS[to], early ? pen.ink.live : pen.ink.line, early ? 1.5 : 1);
		for (const [x, y, width] of KERNELS) pen.box(x, y, width, 7.6, pen.ink.ice);
		pen.box(HEADER.x, HEADER.y, HEADER.width, HEADER.height, pen.ink.ice, 0.35);
		const rand = random(9);
		for (let i = 0; i < 84; i++) pen.box(HEADER.x - 15.4 + 6.17 * (i % 6), HEADER.y - 39 + 6 * Math.floor(i / 6), 2.1, 1.7, pen.ink.live, rand() > 0.5 ? 0.9 : 0.2);
	},
};

export function openSketches(start: Theme): Stage {
	const redraws: (() => void)[] = [];
	let theme = start;
	return {
		add(canvas) {
			const ctx = canvas.getContext('2d', { alpha: false })!;
			const draw = () => {
				fitCanvas(canvas, 2);
				const { width, height } = canvas;
				const ink = INKS[theme];
				const ground = ctx.createLinearGradient(0, 0, 0, height);
				ink.ground.forEach((color, i) => ground.addColorStop(i, color));
				ctx.resetTransform();
				ctx.globalAlpha = 1;
				ctx.fillStyle = ground;
				ctx.fillRect(0, 0, width, height);
				const scale = (width / canvas.clientWidth) * Math.min(1, canvas.clientWidth / WIDTH);
				ctx.setTransform(scale, 0, 0, -scale, width / 2, height / 2);
				SKETCHES[canvas.dataset.scene!](new Pen(ctx, ink));
			};
			redraws.push(draw);
			new ResizeObserver(draw).observe(canvas);
		},
		setTheme(next) {
			theme = next;
			for (const redraw of redraws) redraw();
		},
	};
}
