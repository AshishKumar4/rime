// Which tile a launched CTA takes (rime-schedule's GridRemap::eval): in launch order, in bands
// a few tiles wide, or in bands from the heavy end of a causal mask.
import type { State } from './live';

const [WIDE, HIGH] = [8, 5];
export const REMAPS = ['Identity', 'SwizzleGroup', 'CausalBandPartition'];
export const START: State = { remap: 1, group: 2 };

function swizzle(gx: number, gy: number, group: number, rx: number, ry: number): [number, number] {
	if (group <= 1) return [rx, ry];
	const linear = ry * gx + rx;
	const panel = Math.floor(linear / (group * gy));
	const rest = linear % (group * gy);
	const left = panel * group;
	const width = Math.max(1, Math.min(gx - left, group));
	return [left + (rest % width), Math.floor(rest / width)];
}
function place(remap: number, group: number, rx: number, ry: number): [number, number] {
	if (remap === 0) return [rx, ry];
	const [x, y] = swizzle(WIDE, HIGH, group, rx, ry);
	return remap === 2 ? [WIDE - 1 - x, y] : [x, y];
}

export function view({ remap, group }: State): string {
	const order = Array<number>(WIDE * HIGH).fill(0);
	for (let ry = 0; ry < HIGH; ry++) for (let rx = 0; rx < WIDE; rx++) {
		const [x, y] = place(remap, group, rx, ry);
		order[y * WIDE + x] = ry * WIDE + rx;
	}
	const wave = 10; // CTAs resident together
	return `<div class="grid num" style="--wide: ${WIDE}">${order.map((rank) => `<i class="${rank < wave ? 'first' : ''}" style="--late: ${((100 * rank) / (WIDE * HIGH - 1)).toFixed(0)}%">${rank}</i>`).join('')}</div>
		<p class="mute">${['CTAs take tiles row by row, so neighbors in time share a row of A alone', `bands ${group} ${group > 1 ? 'tiles' : 'tile'} wide, so CTAs launched together read the same rows of A and columns of B from L2`, 'the same bands from the far side, where a causal mask leaves the most work, so no long tile starts last'][remap]}</p>`;
}
