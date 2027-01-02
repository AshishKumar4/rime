// Two cursors over one shared memory (rime-cute/src/storage.rs), and the 128 by 4 tile that
// Blackwell reads block scales in (subbyte.rs).
import type { State } from './live';

const alignUp = (bytes: number, alignment: number) => Math.ceil(bytes / alignment) * alignment;

/** SmemStorage: where the next tile goes, and how far the cursor has come. */
class Storage {
	end = 0;
	constructor(readonly alignment: number) {}
	tile(rows: number, columns: number, bytes: number): [from: number, to: number] {
		const from = this.end;
		this.end = alignUp(from + rows * columns * bytes, this.alignment);
		return [from, from + rows * columns * bytes];
	}
	overlay(other: Storage): void {
		this.end = Math.max(this.end, alignUp(other.end, this.alignment));
	}
}

export const START: State = { stages: 3, rows: 7, row: 37, block: 2 };
const SPAN = 1152;

/** The offset of a scale, blackwell_scale_factor_layout_128x4 over 256 rows and 8 scale columns. */
const COLUMNS = 8;
const scale = (row: number, block: number) => {
	const lane = (row % 128) % 32;
	const rep = Math.floor((row % 128) / 32);
	const tile = Math.floor(row / 128) * (COLUMNS / 4) + Math.floor(block / 4);
	return { lane, rep, tile, offset: 512 * tile + 16 * lane + 4 * rep + (block % 4) };
};

export function view({ stages, rows, row, block }: State): string {
	const operands = new Storage(128);
	const epilogue = new Storage(16);
	const ring = Array.from({ length: stages }, () => operands.tile(1, 64, 2));
	const out = epilogue.tile(rows, 16, 4);
	operands.overlay(epilogue);
	const barriers = operands.tile(1, 8, 2);
	const place = ([from, to]: [number, number]) => `top: ${(100 * from) / SPAN}%; height: ${(100 * (to - from)) / SPAN}%`;
	const apart = ring[stages - 1][1] + out[1] + 16;
	const lines = Array.from({ length: SPAN / 128 }, (_, i) => `<span style="top: ${(100 * 128 * i) / SPAN}%">${128 * i}</span>`).join('');
	const at = scale(row, block);
	const cells = Array.from({ length: 32 * 16 }, (_, i) => {
		const [lane, byte] = [Math.floor(i / 16), i % 16];
		const here = lane === at.lane && byte === at.offset % 16;
		return `<i class="${here ? 'here' : byte >> 2 === at.rep ? 'rep' : ''} ${lane === at.lane ? 'lane' : ''}"></i>`;
	}).join('');
	return `<section>
			<p class="name">One base, two lifetimes</p>
			<div class="memory num"><div class="rule">${lines}</div>
				<div class="phase"><em>K loop</em><div>${ring.map((tile, i) => `<i class="ice" style="${place(tile)}">A, stage ${i}</i>`).join('')}</div></div>
				<div class="phase"><em>epilogue</em><div><i class="violet" style="${place(out)}">rows out</i></div></div>
				<i class="amber barrier" style="${place([barriers[0], barriers[0] + 24])}">mbarriers, whole kernel</i>
			</div>
			<dl class="facts"><div><dt>operand ring ends</dt><dd>${ring[stages - 1][1]}</dd></div><div><dt>epilogue ends, aligned up to 128</dt><dd>${alignUp(out[1], 128)}</dd></div><div class="amber"><dt>barriers at the larger</dt><dd>${barriers[0]}</dd></div><div><dt>bytes, and with nothing overlaid</dt><dd>${barriers[1]}, ${apart}</dd></div></dl>
		</section>
		<section>
			<p class="name">A scale's place in its tile</p>
			<div class="scales"><div class="minis">${[0, 1, 2, 3].map((tile) => `<i class="${tile === at.tile ? 'on' : ''}">${tile}</i>`).join('')}</div><div class="tile">${cells}</div></div>
			<dl class="facts"><div><dt>tile of 512 bytes</dt><dd>${at.tile}</dd></div><div><dt>lane, row mod 32</dt><dd>${at.lane}</dd></div><div><dt>quarter of the lane, by 32 rows</dt><dd>${at.rep}</dd></div><div class="ice"><dt class="mono">512·${at.tile} + 16·${at.lane} + 4·${at.rep} + ${block % 4}</dt><dd>${at.offset}</dd></div></dl>
		</section>`;
}
