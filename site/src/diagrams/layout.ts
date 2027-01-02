// CuTe's layout algebra on whole numbers, as rime-cute/src/layout.rs does it: a layout is a
// list of modes, each an extent and a stride, read with the first mode fastest.
import type { State } from './live';

export type Mode = [size: number, stride: number];
export type Flat = Mode[];

export const size = (layout: Flat): number => layout.reduce((total, [s]) => total * s, 1);

/** The offset of a flat index. */
export function at(layout: Flat, index: number): number {
	let offset = 0;
	for (const [s, d] of layout) {
		offset += (index % s) * d;
		index = Math.floor(index / s);
	}
	return offset;
}

/** The layout that fills the gaps `layout` leaves, up to `cotarget` elements. */
export function complement(layout: Flat, cotarget: number): Flat {
	const filled: Flat = [];
	let reach = 1;
	for (const [s, d] of [...layout].sort((a, b) => a[1] - b[1])) {
		if (d > reach) filled.push([d / reach, reach]);
		reach = s * d;
	}
	if (cotarget > reach) filled.push([Math.ceil(cotarget / reach), reach]);
	return filled;
}

/** `outer` read at the offsets of `inner`, mode by mode. */
export function compose(outer: Flat, inner: Flat): Flat {
	return inner.flatMap(([size, stride]) => {
		const modes: Flat = [];
		let [left, skip] = [size, stride];
		outer.forEach(([s, d], i) => {
			if (i === outer.length - 1) {
				if (left > 1 || !modes.length) modes.push([left, skip * d]);
				return;
			}
			const take = Math.min(left, Math.max(1, Math.ceil(s / skip)));
			if (take > 1) modes.push([take, skip * d]);
			left /= take;
			skip = Math.ceil(skip / s);
		});
		return modes;
	});
}

/** A 4 by 8 row-major matrix, and the tiler that takes two rows and two columns of it. */
const MATRIX: Flat = [[4, 8], [8, 1]];
const TILER: Flat = [[2, 1], [2, 4]];
const REST = complement(TILER, size(MATRIX));
const WITHIN = compose(MATRIX, TILER);
const TILES = compose(MATRIX, REST);

export const STAGES = ['Layout L', 'Tiler T', 'Complement T*', 'Divide'];
export const START: State = { stage: 3, tile: 5, element: 2 };
export const LIMITS = { tile: size(REST) - 1, element: size(TILER) - 1 };

const shape = (layout: Flat): string => `(${layout.map(([s]) => s).join(', ')}) : (${layout.map(([, d]) => d).join(', ')})`;

export function view({ stage, tile, element }: State): string {
	const [ROWS, COLUMNS] = [MATRIX[0][0], MATRIX[1][0]];
	const inside = at(TILER, element);
	const origin = at(REST, tile);
	const index = [inside + origin, inside, origin, inside + origin][stage];
	const offset = at(MATRIX, index);
	const tiled = Array.from({ length: size(TILER) }, (_, e) => at(TILER, e));
	const origins = Array.from({ length: size(REST) }, (_, t) => at(REST, t));
	/** Which tile a flat index falls in, and how the cell is drawn at this stage. */
	const owner = (flat: number) => origins.findIndex((o) => tiled.includes(flat - o));
	const look = (flat: number) => [
		stage === 1 && tiled.includes(flat) ? 'tiler' : '',
		stage === 2 && origins.includes(flat) ? 'origin' : '',
		stage === 3 && owner(flat) === tile ? 'tile' : '',
		stage === 3 && (owner(flat) + Math.floor(owner(flat) / 2)) % 2 ? 'odd' : '',
		flat === index ? 'here' : '',
	].join(' ');
	const cells = Array.from({ length: ROWS * COLUMNS }, (_, k) => {
		const flat = Math.floor(k / COLUMNS) + ROWS * (k % COLUMNS);
		return `<i class="${look(flat)}"><b>${at(MATRIX, flat)}</b><small>${flat}</small></i>`;
	}).join('');
	const strip = Array.from({ length: ROWS * COLUMNS }, (_, memory) => {
		const flat = Math.floor(memory / COLUMNS) + ROWS * (memory % COLUMNS);
		return `<i class="${look(flat)}"></i>`;
	}).join('');
	const rows = [
		['L', shape(MATRIX), 'row-major, 4 × 8'],
		['T', shape(TILER), 'two rows, two columns'],
		['T* = complement(T, 32)', shape(REST), 'every gap T leaves'],
		['L ∘ T', shape(WITHIN), 'inside a tile'],
		['L ∘ T*', shape(TILES), 'from tile to tile'],
	];
	const lit = [[0], [1], [1, 2], [3, 4]][stage];
	const sum = [`L(${index})`, `L(T(${element}))`, `L(T*(${tile}))`, `(L ∘ T)(${element}) + (L ∘ T*)(${tile})`][stage];
	const worked = stage === 3 ? `${at(WITHIN, element)} + ${at(TILES, tile)}` : `L(${index})`;
	return `<div class="matrix">
			<p class="cap"><span><b>offset</b>, flat index under it</span></p>
			<div class="cells num">${cells}</div>
			<p class="cap"><span>memory, offsets 0 to 31</span></p>
			<div class="strip">${strip}</div>
		</div>
		<div class="algebra">
			<dl>${rows.map(([name, layout, note], i) => `<div class="${lit.includes(i) ? 'lit' : ''}"><dt class="mono">${name}</dt><dd class="mono">${layout}</dd><small>${note}</small></div>`).join('')}</dl>
			<p class="box ice worked num"><span class="mono">${sum}</span><b>${stage === 3 ? `${worked} = ` : ''}${offset}</b><small>row ${index % ROWS}, column ${Math.floor(index / ROWS)}</small></p>
		</div>`;
}
