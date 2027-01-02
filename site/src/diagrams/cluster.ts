// Who holds what in a tcgen05 product: the accumulator columns rime-cute's TiledMma counts, for
// the three shapes a Blackwell kernel issues.
import type { State } from './live';

const LANES = 128;
const CAPACITY = 512; // columns of tensor memory to an SM
export const SHAPES = ['M = 128, 2 CTAs', 'M = 256, 2 CTAs', 'M = 64, 1 CTA'];
export const START: State = { shape: 1, n: 1, buffers: 2 };

interface Region {
	name: string;
	lanes: [number, number][];
	columns: [number, number];
}

/** Each CTA's accumulator regions in one buffer, and the columns they take. */
function regions(shape: number, N: number, cta: number): { take: number; list: Region[] } {
	if (shape === 0) {
		// 64 rows to a CTA: the second half of N goes in lanes 64 to 127.
		const rows = `rows ${64 * cta}–${64 * cta + 63}`;
		return { take: N / 2, list: [
			{ name: `${rows}, N 0–${N / 2 - 1}`, lanes: [[0, 64]], columns: [0, N / 2] },
			{ name: `${rows}, N ${N / 2}–${N - 1}`, lanes: [[64, 128]], columns: [0, N / 2] },
		] };
	}
	if (shape === 1) return { take: N, list: [{ name: `rows ${128 * cta}–${128 * cta + 127}, all of N`, lanes: [[0, 128]], columns: [0, N] }] };
	// Two bands of 64 rows interleave, 16 lanes at a time, from lanes 0 and 16.
	const band = (base: number): [number, number][] => [0, 32, 64, 96].map((lane) => [lane + base, lane + base + 16]);
	return { take: N, list: [{ name: 'band 0, rows 0–63', lanes: band(0), columns: [0, N] }, { name: 'band 1, rows 64–127', lanes: band(16), columns: [0, N] }] };
}

export function view({ shape, n, buffers }: State): string {
	const N = [128, 256][n];
	const ctas = shape === 2 ? 1 : 2;
	const columns = regions(shape, N, 0).take * buffers;
	const fits = columns <= CAPACITY;
	const cards = Array.from({ length: ctas }, (_, cta) => {
		const { take, list } = regions(shape, N, cta);
		const drawn = Array.from({ length: buffers }, (_, buffer) => list.flatMap(({ lanes, columns: [from, to] }, part) => lanes.map(([low, high]) => `<i class="part-${part} ${buffer ? 'second' : ''}" style="left: ${(100 * (from + buffer * take)) / CAPACITY}%; width: ${(100 * (to - from)) / CAPACITY}%; top: ${(100 * low) / LANES}%; height: ${(100 * (high - low)) / LANES}%"></i>`)).join('')).join('');
		return `<div class="cta ${cta ? '' : 'leads'}"><p><b>CTA ${cta}</b><span>${cta ? 'joins' : ctas > 1 ? 'leads: one thread issues' : 'one thread issues'}</span></p>
			<div class="loads"><span class="chip ice">A, ${ctas > 1 ? `half ${cta}` : 'all'}</span><span class="chip violet">B, ${ctas > 1 ? `half ${cta}` : 'all'}</span><small>by TMA</small></div>
			<div class="tmem">${drawn}</div><p class="scale num"><span>column 0</span><span>512</span></p>
			<p class="keys num">${list.map(({ name }, part) => `<span><i class="part-${part}"></i>${name}</span>`).join('')}</p></div>`;
	}).join('');
	return `<div class="ctas ${ctas > 1 ? 'two' : ''}">${cards}${ctas > 1 ? '<p class="joined"><span class="mono">tcgen05.mma cta_group::2</span></p>' : ''}</div>
		<p class="sum num ${fits ? '' : 'coral'}"><span>${['N / 2', 'N', 'N'][shape]} = ${regions(shape, N, 0).take} columns × ${buffers} ${buffers > 1 ? 'buffers' : 'buffer'}</span><b>${columns} of ${CAPACITY}</b></p>`;
}
